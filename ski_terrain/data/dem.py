"""Download a DEM from USGS 3DEP and resample it onto the local grid.

z[j, i] is the elevation at the cell center x = x0 + i*dx, y = y0 + j*dy. Row 0 is the southernmost,
which is flipped from the usual raster order.

Definitions:
    Digital Elevation Model (DEM): A grid of ground elevations that represents the shape of the
        land.
    U.S. Geological Survey (USGS): The federal agency that studies and maps the land of the United
        States.
    3D Elevation Program (3DEP): The USGS program that maps the elevation of the United States.
    Coordinate Reference System (CRS): A system that ties coordinates to locations on Earth.
    EPSG code: A number that identifies a CRS in a public registry.
    Raster: A grid of equally sized cells that each hold a value, like the pixels of an image.
    GeoTIFF: An image file that also stores where on Earth the image belongs.
    Affine transform: A formula that moves, scales, rotates or skews coordinates and keeps straight
        lines straight.
    Not a Number (NaN): A floating-point value that stands for a missing or undefined number.
"""

from __future__ import annotations

import math
import os
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import rasterio
from affine import Affine
from pyproj import Transformer
from rasterio.warp import Resampling, reproject


@dataclass(frozen=True)
class Grid:
    """Regular grid in local meters, offset from a projected CRS by (origin_e, origin_n).

    Attributes:
        crs: Projected CRS, such as "EPSG:32615".
        origin_e: Easting of the local origin.
        origin_n: Northing of the local origin.
        x0: Local x of the center of cell [0, 0], the southwest corner.
        y0: Local y of the center of cell [0, 0].
        dx: Column spacing in meters.
        dy: Row spacing in meters.
        nx: Number of columns.
        ny: Number of rows.
    """

    crs: str
    origin_e: float
    origin_n: float
    x0: float
    y0: float
    dx: float
    dy: float
    nx: int
    ny: int

    @property
    def shape(self) -> tuple[int, int]:
        """Grid shape as (ny, nx)."""
        return (self.ny, self.nx)

    def xs(self) -> np.ndarray:
        """Return the local x of each column center, in meters."""
        return self.x0 + np.arange(self.nx) * self.dx

    def ys(self) -> np.ndarray:
        """Return the local y of each row center, in meters, south to north."""
        return self.y0 + np.arange(self.ny) * self.dy

    def local_bounds(self) -> tuple[float, float, float, float]:
        """Return the outer cell edges as (xmin, ymin, xmax, ymax), in local meters."""
        return (
            self.x0 - self.dx / 2,
            self.y0 - self.dy / 2,
            self.x0 + (self.nx - 0.5) * self.dx,
            self.y0 + (self.ny - 0.5) * self.dy,
        )

    def projected_bounds(self) -> tuple[float, float, float, float]:
        """Return the outer cell edges as (xmin, ymin, xmax, ymax), in `crs`."""
        xmin, ymin, xmax, ymax = self.local_bounds()
        return (xmin + self.origin_e, ymin + self.origin_n, xmax + self.origin_e, ymax + self.origin_n)

    def northup_transform(self, local: bool = False) -> Affine:
        """Return the affine transform for this grid as a north-up raster.

        Args:
            local: Use local coordinates instead of `crs`.

        Returns:
            Transform from (column, row) to (x, y), where row 0 is the northernmost.
        """
        xmin, _, _, ymax = self.projected_bounds() if not local else self.local_bounds()
        return Affine(self.dx, 0.0, xmin, 0.0, -self.dy, ymax)


def make_grid(
    proj_bounds: tuple[float, float, float, float],
    res: float,
    crs: str,
    origin_round: float = 100.0,
) -> Grid:
    """Create a grid that covers a bounding box.

    Args:
        proj_bounds: (xmin, ymin, xmax, ymax) to cover, in `crs`.
        res: Grid spacing in meters.
        crs: Projected CRS, such as "EPSG:32615".
        origin_round: Round the origin down to a multiple of this many meters.

    Returns:
        The grid. Rounding can make it slightly larger than `proj_bounds`.
    """
    minE, minN, maxE, maxN = proj_bounds
    origin_e = math.floor(minE / origin_round) * origin_round
    origin_n = math.floor(minN / origin_round) * origin_round
    nx = int(math.ceil((maxE - origin_e) / res))
    ny = int(math.ceil((maxN - origin_n) / res))
    return Grid(crs, float(origin_e), float(origin_n), res / 2, res / 2, float(res), float(res), nx, ny)


def reproject_to_grid(
    src: np.ndarray,
    src_transform: Affine,
    src_crs,
    grid: Grid,
    src_nodata: float | None = None,
    resampling: Resampling = Resampling.bilinear,
) -> np.ndarray:
    """Resample a north-up raster onto a grid.

    Args:
        src: 2-D raster. Row 0 is the northernmost.
        src_transform: Affine transform of `src`.
        src_crs: CRS of `src`.
        grid: Target grid.
        src_nodata: Value that marks missing data, in addition to NaN.
        resampling: Interpolation method.

    Returns:
        (ny, nx) float32 array. Row 0 is the southernmost. NaN marks missing data.
    """
    src = np.asarray(src, dtype=np.float32)
    if src_nodata is not None and not np.isnan(src_nodata):
        src = np.where(src == src_nodata, np.nan, src)
    dst = np.full(grid.shape, np.nan, dtype=np.float32)
    reproject(
        source=src,
        destination=dst,
        src_transform=src_transform,
        src_crs=src_crs,
        src_nodata=np.nan,
        dst_transform=grid.northup_transform(),
        dst_crs=grid.crs,
        dst_nodata=np.nan,
        resampling=resampling,
    )
    return np.flipud(dst).copy()


def grid_lonlat_bbox(grid: Grid, pad_deg: float = 0.002) -> tuple[float, float, float, float]:
    """Return the bounding box of a grid in degrees.

    Args:
        grid: Grid to measure.
        pad_deg: Margin to add on every side, in degrees. The default is about 200 m.

    Returns:
        (west, south, east, north) in WGS 84.
    """
    t = Transformer.from_crs(grid.crs, "EPSG:4326", always_xy=True)
    w, s, e, n = t.transform_bounds(*grid.projected_bounds(), densify_pts=21)
    return (w - pad_deg, s - pad_deg, e + pad_deg, n + pad_deg)


def configure_hyriver_cache(raw_dir: Path) -> None:
    """Disable the HTTP cache in HyRiver, the library behind py3dep.

    We already save the final GeoTIFF, so the cache would store everything twice. Any HYRIVER_*
    environment variables you've set take priority.

    Args:
        raw_dir: Folder for cache files, in case the cache is turned back on.
    """
    raw_dir.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("HYRIVER_CACHE_DISABLE", "true")
    os.environ.setdefault("HYRIVER_CACHE_NAME", str(raw_dir / "hyriver_aiohttp_cache.sqlite"))
    os.environ.setdefault("HYRIVER_CACHE_NAME_HTTP", str(raw_dir / "hyriver_http_cache.sqlite"))


def fetch_3dep_dem(
    lonlat_bbox: tuple[float, float, float, float],
    out: Path,
    src_res: int = 2,
    refresh: bool = False,
) -> Path:
    """Download a DEM from USGS 3DEP as a GeoTIFF.

    Args:
        lonlat_bbox: (west, south, east, north) in degrees.
        out: Output file, a north-up raster in EPSG:5070. Reused if it already exists.
        src_res: Resolution to request, in meters.
        refresh: Download again even if `out` exists.

    Returns:
        The path in `out`.
    """
    if out.exists() and not refresh:
        return out
    configure_hyriver_cache(out.parent)
    import py3dep  # slow to import, so only when needed
    from xarray.backends.file_manager import FILE_CACHE

    dem = py3dep.get_map("DEM", lonlat_bbox, resolution=src_res, geo_crs=4326, crs=5070)
    dem = dem.astype("float32")
    dem.rio.write_nodata(np.nan, encoded=False, inplace=True)
    dem.rio.to_raster(out, compress="deflate")
    FILE_CACHE.clear()  # py3dep leaves files open, which prints "Error in sys.excepthook" when Python exits
    return out


def load_dem_to_grid(tif_path: Path, grid: Grid) -> np.ndarray:
    """Load a DEM from a GeoTIFF and resample it onto a grid.

    Args:
        tif_path: GeoTIFF to read. Only the first band is used.
        grid: Target grid.

    Returns:
        (ny, nx) float32 elevations in meters. Row 0 is the southernmost. NaN marks missing data.
    """
    with rasterio.open(tif_path) as ds:
        arr = ds.read(1).astype(np.float32)
        return reproject_to_grid(arr, ds.transform, ds.crs, grid, src_nodata=ds.nodata)


def bilinear_sampler(z: np.ndarray, x0: float, y0: float, dx: float, dy: float):
    """Create a function that interpolates elevation at any point.

    Missing data is filled from the nearest valid cell, or with 0 if the whole grid is missing. Points
    outside the grid use the value at the nearest edge.

    Args:
        z: (ny, nx) elevations. Row 0 is the southernmost.
        x0: Local x of z[0, 0], in meters.
        y0: Local y of z[0, 0], in meters.
        dx: Column spacing in meters.
        dy: Row spacing in meters.

    Returns:
        Function elev(x, y) that accepts scalars or arrays in local meters.
    """
    from scipy import ndimage

    zf = z
    if np.isnan(z).any():
        mask = np.isnan(z)
        if mask.all():
            zf = np.zeros_like(z)
        else:
            idx = ndimage.distance_transform_edt(mask, return_distances=False, return_indices=True)
            zf = z[tuple(idx)]

    def elev(x, y):
        x = np.asarray(x, float)
        y = np.asarray(y, float)
        coords = np.vstack([np.ravel((y - y0) / dy), np.ravel((x - x0) / dx)])
        out = ndimage.map_coordinates(zf, coords, order=1, mode="nearest")
        return out.reshape(np.broadcast(x, y).shape) if out.size > 1 or x.shape else float(out[0])

    return elev
