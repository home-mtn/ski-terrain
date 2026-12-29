"""Generate a synthetic ski hill for the tests.

It has one lift and a 1.6 km trail with a gentle start, a steep 22-degree pitch, a 15-degree section
with rollers, two doglegs and a long runout. The files match what `ski-terrain fetch` writes, so every
command works on them.

Run `uv run tests/synthetic_hill.py` to write it to cache/demo/.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from ski_terrain.interfaces import Run, SurfaceType
from ski_terrain.sources import SYNTHETIC, notice

AREA = "demo"

# (start, end) distance downhill in m, slope in degrees
PROFILE = ((0, 200, 5.0), (200, 550, 22.0), (550, 1000, 15.0), (1000, 1600, 8.0))
CENTERLINE = ((300, 1590), (300, 1400), (360, 1250), (360, 1100), (250, 950), (250, 800),
              (330, 650), (330, 400), (280, 200), (280, 20))
TRAIL_HALF_WIDTH = 15.0


def make_demo(cache_root: str | Path = "cache", res: float = 2.0, name: str = AREA) -> Path:
    """Write the demo area in the same format as a fetched one.

    Args:
        cache_root: Folder that holds the areas.
        res: Grid spacing in meters.
        name: Name of the area.

    Returns:
        Folder of the demo area.
    """
    from rasterio import features
    from shapely.geometry import LineString

    from ski_terrain.data.build import NOTICE_FILE, write_runs, write_surface, write_terrain
    from ski_terrain.data.dem import Grid

    out = Path(cache_root) / name
    out.mkdir(parents=True, exist_ok=True)
    nx, ny = int(600 / res), int(1600 / res)
    g = Grid("EPSG:32615", 500000.0, 4600000.0, res / 2, res / 2, res, res, nx, ny)  # nowhere in particular
    ys = g.y0 + np.arange(ny) * res
    xs = g.x0 + np.arange(nx) * res
    d = 1600.0 - ys  # distance downhill from the top edge
    slope = np.zeros_like(d)
    for a, b, s in PROFILE:
        slope[(d >= a) & (d < b)] = s
    k = max(1, int(30 / res))
    slope = np.convolve(np.pad(slope, k, mode="edge"), np.ones(k) / k, mode="same")[k:-k]  # blend the breaks
    z_profile = 1000.0 + np.cumsum(np.tan(np.radians(slope)) * res)  # rises toward the top (+y)
    X, Y = np.meshgrid(xs, ys)
    D = 1600.0 - Y
    Z = np.tile(z_profile[:, None], (1, nx))
    Z += np.where((D > 600) & (D < 950), 1.6 * np.sin(2 * np.pi * D / 35.0), 0.0)  # rollers
    Z += 0.02 * (X - 300.0)  # a slight cross-slope

    line = LineString(CENTERLINE)
    north_up = features.rasterize(
        [(line.buffer(TRAIL_HALF_WIDTH), int(SurfaceType.GROOMED))], out_shape=(ny, nx),
        transform=g.northup_transform(local=True), fill=int(SurfaceType.OFF_TRAIL),
    ).astype(np.uint8)
    write_terrain(out / "terrain.npz", Z.astype(np.float32), g)
    write_surface(out / "surface.npz", np.flipud(north_up).copy(), SYNTHETIC)
    run = Run(id="demo:1", name="Demo Trail", difficulty="advanced", grooming="classic",
              centerline=np.array(CENTERLINE, float), osm_ids=[])
    from ski_terrain.data.trails import Lift

    lift = Lift(id="demo:lift", name="Demo Chair", type="chair_lift", line=np.array([(390.0, 60.0), (390.0, 1575.0)]))
    write_runs(out / "runs.json", [run], [lift], SYNTHETIC)
    used = [{**SYNTHETIC, "files": ["terrain.npz", "surface.npz", "runs.json"]}]
    (out / "meta.json").write_text(json.dumps({"name": name, "attribution": "", "sources": used}) + "\n", encoding="utf-8")
    (out / NOTICE_FILE).write_text(notice(used), encoding="utf-8")
    return out


if __name__ == "__main__":
    print(f"Wrote {make_demo()}/")
