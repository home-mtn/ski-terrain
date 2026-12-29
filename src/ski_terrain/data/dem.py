"""Elevation: fetch the USGS 3DEP bare-earth DTM and resample it onto the local grid.

The local grid follows docs/format.md: cell-centred values, z[j, i] at
x = x0 + i*dx, y = y0 + j*dy, with ROW 0 = SOUTH (flipped from raster order).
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
    """A regular grid in local meters: projected coordinates minus (origin_e, origin_n).

    Attributes:
        crs: The projection, such as "EPSG:32615".
        origin_e: Easting of local x = 0.
        origin_n: Northing of local y = 0.
        x0: Local x of the center of cell [0, 0], in the southwest.
        y0: Local y of the center of cell [0, 0].
        dx: Meters between columns.
        dy: Meters between rows.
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
        """(ny, nx): rows, then columns."""
        return (self.ny, self.nx)

    def xs(self) -> np.ndarray:
        """Local x of the center of each column, in meters."""
        return self.x0 + np.arange(self.nx) * self.dx

    def ys(self) -> np.ndarray:
        """Local y of the center of each row, in meters, from the south."""
        return self.y0 + np.arange(self.ny) * self.dy

    def local_bounds(self) -> tuple[float, float, float, float]:
        """(xmin, ymin, xmax, ymax) of the cells' outer edges, in local meters."""
        return (
            self.x0 - self.dx / 2,
            self.y0 - self.dy / 2,
            self.x0 + (self.nx - 0.5) * self.dx,
            self.y0 + (self.ny - 0.5) * self.dy,
        )

    def projected_bounds(self) -> tuple[float, float, float, float]:
        """(xmin, ymin, xmax, ymax) of the cells' outer edges, in `crs`."""
        xmin, ymin, xmax, ymax = self.local_bounds()
        return (xmin + self.origin_e, ymin + self.origin_n, xmax + self.origin_e, ymax + self.origin_n)

    def northup_transform(self, local: bool = False) -> Affine:
        """Transform of the same grid as a north-up raster, whose row 0 is in the north.

        Args:
            local: Whether to place it in local meters. If not, it's placed in `crs`.

        Returns:
            The transform from (column, row) to (x, y).
        """
        xmin, _, _, ymax = self.projected_bounds() if not local else self.local_bounds()
        return Affine(self.dx, 0.0, xmin, 0.0, -self.dy, ymax)


def make_grid(
    proj_bounds: tuple[float, float, float, float],
    res: float,
    crs: str,
    origin_round: float = 100.0,
) -> Grid:
    """Lay a grid over a box.

    The origin is the southwest corner, rounded down, and the first cell's edges start there.

    Args:
        proj_bounds: (xmin, ymin, xmax, ymax) to cover, in `crs`.
        res: Meters between points.
        crs: The projection, such as "EPSG:32615".
        origin_round: Round the origin down to a multiple of this, in meters.

    Returns:
        The grid. It covers the box, and a little more where the numbers don't divide evenly.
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
    """Resample a raster onto a grid.

    Args:
        src: 2-D raster, row 0 in the north.
        src_transform: Its transform from (column, row) to coordinates in `src_crs`.
        src_crs: Its projection.
        grid: The grid to resample onto.
        src_nodata: Value that means there's no data. NaN always does.
        resampling: How to interpolate.

    Returns:
        (ny, nx) float32, row 0 in the south. NaN where the raster has no data.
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
    """The box around a grid, in degrees.

    Args:
        grid: The grid.
        pad_deg: Margin to add on each side, in degrees. The default is about 200 m.

    Returns:
        (west, south, east, north) in WGS 84.
    """
    t = Transformer.from_crs(grid.crs, "EPSG:4326", always_xy=True)
    w, s, e, n = t.transform_bounds(*grid.projected_bounds(), densify_pts=21)
    return (w - pad_deg, s - pad_deg, e + pad_deg, n + pad_deg)


def configure_hyriver_cache(raw_dir: Path) -> None:
    """Turn off the HTTP cache of HyRiver, which py3dep uses.

    The GeoTIFF is kept already, and the HTTP cache would hold the same data again. If something turns
    it back on, its files go in `raw_dir`. Environment variables that are already set are left alone.

    Args:
        raw_dir: The area's folder for downloads. It's made if it isn't there.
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
    """Download elevation from USGS 3DEP, unless it's there already.

    Args:
        lonlat_bbox: (west, south, east, north) in degrees.
        out: GeoTIFF to write. It's north-up, in EPSG:5070.
        src_res: Meters between points to ask for.
        refresh: Download even if `out` is there.

    Returns:
        `out`.
    """
    if out.exists() and not refresh:
        return out
    configure_hyriver_cache(out.parent)
    import py3dep  # heavy import; keep it lazy

    dem = py3dep.get_map("DEM", lonlat_bbox, resolution=src_res, geo_crs=4326, crs=5070)
    dem = dem.astype("float32")
    dem.rio.write_nodata(np.nan, encoded=False, inplace=True)
    dem.rio.to_raster(out, compress="deflate")
    return out


def load_dem_to_grid(tif_path: Path, grid: Grid) -> np.ndarray:
    """Read a GeoTIFF of elevation and resample it onto a grid.

    Args:
        tif_path: The file. Its first band is used.
        grid: The grid.

    Returns:
        (ny, nx) float32 elevations, row 0 in the south. NaN where there's none.
    """
    with rasterio.open(tif_path) as ds:
        arr = ds.read(1).astype(np.float32)
        return reproject_to_grid(arr, ds.transform, ds.crs, grid, src_nodata=ds.nodata)


def bilinear_sampler(z: np.ndarray, x0: float, y0: float, dx: float, dy: float):
    """Make a function that looks up elevation between grid points.

    Gaps are filled from the nearest point with elevation, or with 0 if none has any. Outside the
    grid it gives the value at the edge.

    Args:
        z: (ny, nx) elevations, row 0 in the south.
        x0: Local x of z[0, 0], in meters.
        y0: Local y of z[0, 0], in meters.
        dx: Meters between columns.
        dy: Meters between rows.

    Returns:
        elev(x, y), for scalars or arrays of local meters.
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
