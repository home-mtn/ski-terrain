"""Export a fetched area to text files that other programs can read (docs/format.md).

    terrain.json       grid, decoding parameters and credits
    coef.b64.txt       B-spline coefficients of the ground (USGS, public domain)
    surface.b64.txt    trails and woods, one byte per grid point (OpenStreetMap, ODbL)
    NOTICE.txt         data sources and license terms

Exports use local coordinates and don't include the area's name or location.

Definitions:
    U.S. Geological Survey (USGS): The federal agency that studies and maps the land of the United
        States.
    Open Database License (ODbL): A license that lets anyone use and change a database, as long as
        they give credit and share the changed database under the same license.
    B-spline: A smooth curve or surface built from polynomial pieces. Its shape is set by numbers
        called coefficients.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from ski_terrain import sources
from ski_terrain.data.build import NOTICE_FILE, SURFACE_FILE, TERRAIN_FILE, load_meta
from ski_terrain.encode import decode_coefficients, decode_u8, encode_coefficients, encode_u8
from ski_terrain.interfaces import SurfaceType
from ski_terrain.terrain import _SPLINE_PAD, Heightfield

FORMAT = 1
FILES = {"coef": "coef.b64.txt", "surface": "surface.b64.txt"}


def export_area(area_dir: str | Path, out: str | Path, snow_sigma_m: float = 3.0) -> dict:
    """Export a fetched area as text files.

    Args:
        area_dir: Folder of the area, such as cache/my-hill.
        out: Output folder. Created if it doesn't exist.
        snow_sigma_m: Sigma of the smoothing, in meters. 0 disables it.

    Returns:
        Contents of terrain.json.
    """
    area_dir, out = Path(area_dir), Path(out)
    meta = load_meta(area_dir)
    hf = Heightfield.load(area_dir, snow_sigma_m=snow_sigma_m)
    has_surface = (area_dir / SURFACE_FILE).exists()
    out.mkdir(parents=True, exist_ok=True)

    coef_meta, coef_text = encode_coefficients(hf.coefficients())
    (out / FILES["coef"]).write_text(coef_text, encoding="ascii")
    # Without OpenStreetMap, this only marks cells with no elevation
    (out / FILES["surface"]).write_text(encode_u8(hf.surface), encoding="ascii")

    shipped = {TERRAIN_FILE: [FILES["coef"]] + ([] if has_surface else [FILES["surface"]]), SURFACE_FILE: [FILES["surface"]]}
    used = [{**s, "files": [f for src in s["files"] for f in shipped.get(src, [])]} for s in meta["sources"]]
    h = hf.node_heights()
    doc = {
        "format": FORMAT,
        "grid": {"x0": hf.x0, "y0": hf.y0, "dx": hf.dx, "dy": hf.dy, "nx": hf.nx, "ny": hf.ny},
        "coef": {**coef_meta, "pad": _SPLINE_PAD},
        "z_min": float(np.floor(h.min())),
        "z_max": float(np.ceil(h.max())),
        "snow_sigma_m": snow_sigma_m,
        "surface_codes": {t.name: int(t) for t in SurfaceType},
        "files": FILES,
        "attribution": sources.credit(used),
        "sources": used,
    }
    (out / "terrain.json").write_text(json.dumps(doc, indent=1, ensure_ascii=False), encoding="utf-8")
    (out / NOTICE_FILE).write_text(sources.notice(used), encoding="utf-8")
    return doc


def load_export(folder: str | Path) -> Heightfield:
    """Load an exported area without scipy.

    This is also the reference for reading an export from another language.

    Args:
        folder: Folder written by `export_area`.

    Returns:
        The heightfield. It has no CRS or origin, because exports don't include them.

    Raises:
        ValueError: If the export uses an unsupported format version.
    """
    folder = Path(folder)
    doc = json.loads((folder / "terrain.json").read_text(encoding="utf-8"))
    if doc.get("format") != FORMAT:
        raise ValueError(f"{folder} is format {doc.get('format')}, and this reads {FORMAT}")
    g = doc["grid"]
    coef = decode_coefficients(doc["coef"], (folder / doc["files"]["coef"]).read_text(encoding="ascii"))
    surface = decode_u8((folder / doc["files"]["surface"]).read_text(encoding="ascii"), (g["ny"], g["nx"]))
    return Heightfield.from_coefficients(coef, g["x0"], g["y0"], g["dx"], g["dy"], surface, snow_sigma_m=doc["snow_sigma_m"])
