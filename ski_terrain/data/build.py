"""Download the terrain in a bounding box and write it to cache/<name>/ (docs/format.md).

OpenStreetMap data is under the ODbL and USGS elevation is in the public domain, so they're always
written to separate files.

Definitions:
    U.S. Geological Survey (USGS): The federal agency that studies and maps the land of the United
        States.
    3D Elevation Program (3DEP): The USGS program that maps the elevation of the United States.
    Open Database License (ODbL): A license that lets anyone use and change a database, as long as
        they give credit and share the changed database under the same license.
    World Geodetic System 1984 (WGS 84): The coordinate system used by GPS, in degrees of longitude
        and latitude.
    Universal Transverse Mercator (UTM): A set of map projections that splits the world into 60
        zones and measures positions in meters.
    Coordinate Reference System (CRS): A system that ties coordinates to locations on Earth.
    EPSG code: A number that identifies a CRS in a public registry.
    Rasterize: To convert lines and shapes into a grid of cells.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import re
import sys
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
from pyproj import Transformer
from rasterio import features
from shapely.affinity import translate
from shapely.geometry import LineString, box, mapping

from ski_terrain import sources
from ski_terrain.data import dem as demmod
from ski_terrain.data import osm
from ski_terrain.data.trails import (
    DEFAULT_WIDTH_M,
    Lift,
    ParsedOSM,
    build_runs,
    parse_forests,
    parse_osm,
)
from ski_terrain.interfaces import Run, SurfaceType

TERRAIN_FILE = "terrain.npz"
SURFACE_FILE = "surface.npz"
RUNS_FILE = "runs.json"
META_FILE = "meta.json"
NOTICE_FILE = "NOTICE.txt"
MAX_NODES = 8_000_000  # keeps a grid small enough to hold in memory anywhere, and the downloads modest


def log_stderr(msg: str) -> None:
    """Print a progress message to stderr, so stdout only has results.

    Args:
        msg: Message to print.
    """
    print(msg, file=sys.stderr, flush=True)


def count(n: int, what: str) -> str:
    """Format a count with its noun, such as "1 run" or "2 runs".

    Args:
        n: The count.
        what: Singular noun. Only works for plurals that add "s".

    Returns:
        The formatted text.
    """
    return f"{n} {what}{'' if n == 1 else 's'}"


def default_cache_root() -> Path:
    """Return SKI_TERRAIN_CACHE_DIR, or ./cache if it isn't set."""
    return Path(os.environ.get("SKI_TERRAIN_CACHE_DIR", "cache"))


def area_dir(name: str, cache_root: Path | None = None) -> Path:
    """Return the folder for an area. The folder may not exist yet.

    Args:
        name: Name of the area. Must be a plain folder name, not a path.
        cache_root: Folder that holds the areas. None uses `default_cache_root()`.

    Returns:
        Path of the folder.

    Raises:
        ValueError: If the name has characters other than letters, digits, "-", "_" and ".", or doesn't
            start with a letter or digit.
    """
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]*", name):
        raise ValueError(f"{name!r} can't be a name: use letters, digits, '-', '_' and '.'")
    return Path(cache_root or default_cache_root()) / name


# --------------------------------------------------------------------------- #
# The box
# --------------------------------------------------------------------------- #


@dataclass(frozen=True)
class BBox:
    """Bounding box in WGS 84 degrees, in GeoJSON order.

    Boxes that cross the 180th meridian aren't supported.

    Attributes:
        west: Longitude of the west edge.
        south: Latitude of the south edge.
        east: Longitude of the east edge.
        north: Latitude of the north edge.

    Raises:
        ValueError: If a value is out of range or not finite, or if west >= east or south >= north.

    Example:
        >>> BBox(-93.1, 45.0, -93.0, 45.1).epsg
        32615
    """

    west: float
    south: float
    east: float
    north: float

    def __post_init__(self) -> None:
        w, s, e, n = self.wsen
        if not all(math.isfinite(v) for v in self.wsen):
            raise ValueError("a bounding box is four numbers: west south east north")
        if abs(s) > 90 or abs(n) > 90 or abs(w) > 180 or abs(e) > 180:
            raise ValueError(f"{self.wsen} is out of range. The order is west south east north, in degrees")
        if w >= e or s >= n:
            raise ValueError(f"{self.wsen}: west has to be less than east, and south less than north. "
                             "The order is west south east north, in degrees")

    @property
    def wsen(self) -> tuple[float, float, float, float]:
        """The box as (west, south, east, north)."""
        return (self.west, self.south, self.east, self.north)

    @property
    def epsg(self) -> int:
        """EPSG code of the UTM zone at the center of the box."""
        zone = min(int(((self.west + self.east) / 2 + 180.0) // 6.0) + 1, 60)
        return (32600 if self.south + self.north >= 0 else 32700) + zone


def auto_res(width_m: float, height_m: float, max_nodes: int = MAX_NODES) -> float:
    """Choose the finest grid spacing that fits in `max_nodes`.

    Args:
        width_m: Width of the area in meters.
        height_m: Height of the area in meters.
        max_nodes: Maximum number of grid points.

    Returns:
        Spacing in meters: 2, 3, 4, 5, 6 or 8. A very large area can exceed `max_nodes` even at 8.

    Example:
        >>> auto_res(3000, 3000), auto_res(8000, 8000)
        (2.0, 3.0)
    """
    for r in (2.0, 3.0, 4.0, 5.0, 6.0):
        if (width_m / r + 1) * (height_m / r + 1) <= max_nodes:
            return r
    return 8.0


def plan(bbox: BBox, res: float | None = None) -> demmod.Grid:
    """Compute the grid for a bounding box. Doesn't use the network.

    Args:
        bbox: Area to cover.
        res: Grid spacing in meters, at least 1. None chooses one with `auto_res`.

    Returns:
        A grid that covers the box. Its origin is rounded down to a multiple of 100 m, so it can start
        slightly west and south of the box.

    Raises:
        ValueError: If `res` is below 1, or the grid would be too small or have too many points.
    """
    crs = f"EPSG:{bbox.epsg}"
    bounds = Transformer.from_crs("EPSG:4326", crs, always_xy=True).transform_bounds(*bbox.wsen, densify_pts=21)
    width, height = bounds[2] - bounds[0], bounds[3] - bounds[1]
    if res is not None and not res >= 1:
        raise ValueError("the resolution can't be finer than 1 m")
    grid = demmod.make_grid(bounds, res or auto_res(width, height), crs)
    if min(grid.shape) < 10:
        raise ValueError(f"the box is only {width:.0f} x {height:.0f} m, which is too small for a grid")
    if grid.nx * grid.ny > MAX_NODES:
        raise ValueError(f"the box is {width / 1000:.1f} x {height / 1000:.1f} km, or {grid.nx} x {grid.ny} points at "
                         f"{grid.dx:g} m. The most is {MAX_NODES:,}: use a smaller box or a coarser --res")
    return grid


# --------------------------------------------------------------------------- #
# Surface rasterization
# --------------------------------------------------------------------------- #


def rasterize_surface(parsed: ParsedOSM, grid: demmod.Grid) -> np.ndarray:
    """Rasterize trails and woods onto a grid.

    Where they overlap, groomed trails win over ungroomed trails, and both win over woods. Trails
    mapped as lines are buffered to their tagged width, or to a default width for their difficulty.

    Args:
        parsed: Features in the grid's local coordinates.
        grid: Target grid.

    Returns:
        (ny, nx) uint8 array of SurfaceType values. Row 0 is the southernmost.
    """
    shapes = {SurfaceType.UNGROOMED: [], SurfaceType.GROOMED: []}
    for p in parsed.pieces:
        width = p.props.width or DEFAULT_WIDTH_M.get(p.props.difficulty, 25.0)
        geom = LineString(p.xy).buffer(width / 2.0, cap_style="round", join_style="round")
        shapes[p.props.surface].append(geom)
    for a in parsed.areas:
        shapes[a.props.surface].append(a.polygon)

    out = np.full((grid.ny, grid.nx), int(SurfaceType.OFF_TRAIL), dtype=np.uint8)
    transform = grid.northup_transform(local=True)
    shapes[SurfaceType.TREES] = list(parsed.forests)
    for st in (SurfaceType.TREES, SurfaceType.UNGROOMED, SurfaceType.GROOMED):
        geoms = [(mapping(g), int(st)) for g in shapes[st] if not g.is_empty]
        if geoms:
            features.rasterize(geoms, out=out, transform=transform, all_touched=False)
    return np.flipud(out).copy()  # north-up -> row 0 = south


# --------------------------------------------------------------------------- #
# Reading and writing (docs/format.md)
# --------------------------------------------------------------------------- #


def write_terrain(path: Path, z: np.ndarray, grid: demmod.Grid) -> None:
    """Write terrain.npz, which only contains elevation.

    Args:
        path: Output file. Its folder is created if it doesn't exist.
        z: (ny, nx) elevations in meters. Row 0 is the southernmost. NaN marks missing data.
        grid: Grid that `z` is on.
    """
    assert z.shape == grid.shape
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        path,
        z=z.astype(np.float32),
        x0=np.float64(grid.x0),
        y0=np.float64(grid.y0),
        dx=np.float64(grid.dx),
        dy=np.float64(grid.dy),
        crs=np.array(grid.crs),
        origin_e=np.float64(grid.origin_e),
        origin_n=np.float64(grid.origin_n),
    )


def write_surface(path: Path, surface: np.ndarray, source: dict) -> None:
    """Write surface.npz, including its attribution and license.

    Args:
        path: Output file.
        surface: (ny, nx) SurfaceType values. Row 0 is the southernmost.
        source: Source of the data, from sources.py.
    """
    np.savez_compressed(path, surface=surface.astype(np.uint8), attribution=np.array(source["attribution"]),
                        license=np.array(source["license"]), license_url=np.array(source.get("license_url", "")))


def load_terrain_arrays(directory: Path | str) -> dict:
    """Load terrain.npz, plus surface.npz if it exists.

    Args:
        directory: Folder of the area.

    Returns:
        Dict with the arrays `z` and `surface` (None if there's no surface.npz), the floats `x0`, `y0`,
        `dx`, `dy`, `origin_e` and `origin_n`, and the string `crs`.
    """
    d = Path(directory)
    with np.load(d / TERRAIN_FILE, allow_pickle=False) as f:
        out = {"z": f["z"], "crs": str(f["crs"]), **{k: float(f[k]) for k in ("x0", "y0", "dx", "dy", "origin_e", "origin_n")}}
    out["surface"] = None
    if (d / SURFACE_FILE).exists():
        with np.load(d / SURFACE_FILE, allow_pickle=False) as f:
            out["surface"] = f["surface"]
    return out


def _xy_list(a: np.ndarray | None):
    return None if a is None else [[round(float(x), 3), round(float(y), 3)] for x, y in a]


def run_to_json(r: Run) -> dict:
    """Convert a run to its runs.json format.

    Args:
        r: Run to convert.

    Returns:
        Dict that can be written as JSON. Coordinates are rounded to 1 mm.
    """
    return {
        "id": r.id,
        "name": r.name,
        "difficulty": r.difficulty,
        "grooming": r.grooming,
        "centerline": _xy_list(r.centerline),
        "polygon": _xy_list(r.polygon),
        "osm_ids": list(r.osm_ids),
    }


def lift_to_json(lf: Lift) -> dict:
    """Convert a lift to its runs.json format.

    Args:
        lf: Lift to convert.

    Returns:
        Dict that can be written as JSON. Coordinates are rounded to 1 mm.
    """
    return {"id": lf.id, "name": lf.name, "type": lf.type, "line": _xy_list(lf.line)}


def write_runs(path: Path, runs: list[Run], lifts: list[Lift], source: dict) -> None:
    """Write runs.json, including its attribution and license.

    Args:
        path: Output file. Its folder is created if it doesn't exist.
        runs: Runs to write.
        lifts: Lifts to write.
        source: Source of the data, from sources.py.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    doc = {"attribution": source["attribution"], "license": source["license"], "license_url": source.get("license_url"),
           "runs": [run_to_json(r) for r in runs], "lifts": [lift_to_json(lf) for lf in lifts]}
    path.write_text(json.dumps(doc, indent=1, ensure_ascii=False), encoding="utf-8")


def _runs_doc(directory: Path | str) -> dict:
    p = Path(directory) / RUNS_FILE
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else {"runs": [], "lifts": []}


def load_runs(directory: Path | str) -> list[Run]:
    """Load the runs of a fetched area.

    Args:
        directory: Folder of the area.

    Returns:
        The runs. Empty if the area was fetched without OpenStreetMap.
    """
    return [
        Run(
            id=d["id"],
            name=d["name"],
            difficulty=d["difficulty"],
            grooming=d.get("grooming"),
            centerline=np.asarray(d["centerline"], dtype=np.float64).reshape(-1, 2),
            polygon=None if d.get("polygon") is None else np.asarray(d["polygon"], np.float64),
            osm_ids=list(d.get("osm_ids", [])),
        )
        for d in _runs_doc(directory)["runs"]
    ]


def load_lifts(directory: Path | str) -> list[Lift]:
    """Load the lifts of a fetched area.

    Args:
        directory: Folder of the area.

    Returns:
        The lifts. Empty if the area was fetched without OpenStreetMap.
    """
    return [Lift(d["id"], d.get("name"), d["type"], np.asarray(d["line"], np.float64)) for d in _runs_doc(directory)["lifts"]]


def load_meta(directory: Path | str) -> dict:
    """Load meta.json.

    Args:
        directory: Folder of the area.

    Returns:
        Contents of the file. See docs/format.md.
    """
    return json.loads((Path(directory) / META_FILE).read_text(encoding="utf-8"))


# --------------------------------------------------------------------------- #
# Orchestration
# --------------------------------------------------------------------------- #


def _key(*parts) -> str:
    """Hash a request, so each saved download is only reused for the same request."""
    return hashlib.sha256(repr(parts).encode()).hexdigest()[:10]


def fetch(name: str, bbox: BBox, cache_root: Path | None = None, res: float | None = None, use_osm: bool = False,
          refresh: bool = False, log=log_stderr) -> dict:
    """Download an area and write it to cache/<name>/.

    All downloads finish before any existing files are replaced, so a failed fetch leaves the previous
    version of the area intact.

    Args:
        name: Name of the area. Replaces any existing area with the same name.
        bbox: Area to download.
        cache_root: Folder that holds the areas. None uses `default_cache_root()`.
        res: Grid spacing in meters. None uses 2 m, or coarser for large areas.
        use_osm: Also download trails, lifts and woods from OpenStreetMap, which are under the ODbL.
        refresh: Download again even if raw/ has a saved copy.
        log: Function that receives progress messages.

    Returns:
        Contents of meta.json.

    Raises:
        ValueError: If the name or bounding box is invalid.
        RuntimeError: If USGS has no elevation for the area or can't be reached.
        OSMError: If the OpenStreetMap download fails. Subclass of RuntimeError.
    """
    out_dir = area_dir(name, cache_root)
    grid = plan(bbox, res)
    raw = out_dir / "raw"
    raw.mkdir(parents=True, exist_ok=True)
    log(f"[1/3] Grid {grid.nx} x {grid.ny} @ {grid.dx:g} m in {grid.crs}")

    lonlat = demmod.grid_lonlat_bbox(grid)
    log("[2/3] Elevation from USGS 3DEP ...")
    # The service can fail at one resolution and serve another, so fall back through the others.
    tries = list(dict.fromkeys([max(1, int(round(grid.dx))), 1, 3, 5, 10]))
    for k, r in enumerate(tries):
        try:
            tif = demmod.fetch_3dep_dem(lonlat, raw / f"dem_3dep_5070_{r}m_{_key(lonlat)}.tif", src_res=r, refresh=refresh)
            src_res = r
            break
        except Exception as e:  # py3dep raises ServiceUnavailableError for a bad tile
            if k == len(tries) - 1:
                raise RuntimeError(f"USGS 3DEP sent no elevation for this box ({type(e).__name__}). It may be down, "
                                   "or the box may be outside the United States, which is all it covers.") from e
            log(f"      {r} m failed ({type(e).__name__}); trying {tries[k + 1]} m ...")
    z = demmod.load_dem_to_grid(tif, grid)
    if np.isnan(z).all():
        raise RuntimeError("USGS 3DEP has no elevation in this box. It only covers the United States.")
    nan_frac = float(np.isnan(z).mean())
    log(f"      {np.nanmin(z):.0f} .. {np.nanmax(z):.0f} m, {nan_frac:.2%} without data")

    # Everything is fetched before anything is written, so a failure leaves the last good files alone.
    used, runs, lifts, surface, stamp = [{**sources.USGS, "files": [TERRAIN_FILE]}], [], [], None, None
    if use_osm:
        log("[3/3] Trails, lifts and woods from OpenStreetMap ...")
        query = osm.features_query(demmod.grid_lonlat_bbox(grid, pad_deg=0.0))
        data = osm.run_query(query, raw / f"osm_{_key(query)}.json", refresh, log=log)
        stamp = data.get("osm3s", {}).get("timestamp_osm_base")
        to_proj = Transformer.from_crs("EPSG:4326", grid.crs, always_xy=True)

        def to_xy(lon, lat):
            return to_proj.transform(lon, lat)

        parsed = parse_osm(data, to_xy).shifted(-grid.origin_e, -grid.origin_n).clipped(box(*grid.local_bounds()))
        parsed.forests = [translate(f, -grid.origin_e, -grid.origin_n) for f in parse_forests(data, to_xy)]
        runs = build_runs(parsed, demmod.bilinear_sampler(z, grid.x0, grid.y0, grid.dx, grid.dy))
        lifts = parsed.lifts
        surface = rasterize_surface(parsed, grid)
        used.append({**sources.OSM, "files": [RUNS_FILE, SURFACE_FILE]})
        log(f"      {count(len(runs), 'run')}, {count(len(lifts), 'lift')}, {count(len(parsed.forests), 'wood')}")
    else:
        log("[3/3] Skipping trails, lifts and woods (add --osm to get them)")

    write_terrain(out_dir / TERRAIN_FILE, z, grid)
    if use_osm:
        write_surface(out_dir / SURFACE_FILE, surface, sources.OSM)
        write_runs(out_dir / RUNS_FILE, runs, lifts, sources.OSM)
    else:
        for f in (SURFACE_FILE, RUNS_FILE):  # from an earlier fetch that did use it
            (out_dir / f).unlink(missing_ok=True)
    meta = {
        "name": name,
        "bbox_wsen": list(bbox.wsen),
        "crs": grid.crs,
        "origin_en": [grid.origin_e, grid.origin_n],
        "resolution_m": grid.dx,
        "grid_shape": [grid.ny, grid.nx],
        "z_min": float(np.nanmin(z)),
        "z_max": float(np.nanmax(z)),
        "vertical_datum": "NAVD88",
        "nodata_fraction": nan_frac,
        "dem_request_resolution_m": src_res,
        "runs": len(runs) if use_osm else None,  # None means unknown, not zero
        "lifts": len(lifts) if use_osm else None,
        "osm_timestamp": stamp,
        "fetched_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "attribution": sources.credit(used),
        "sources": used,
    }
    (out_dir / META_FILE).write_text(json.dumps(meta, indent=1, ensure_ascii=False), encoding="utf-8")
    (out_dir / NOTICE_FILE).write_text(sources.notice(used), encoding="utf-8")
    log(f"Wrote {out_dir}/")
    return meta
