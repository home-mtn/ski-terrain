"""The `ski-terrain` command.

Made to be run by people and by programs: nothing asks a question, results go to stdout and
progress to stderr, --json prints one JSON document, and the exit code is 0 only if it worked.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from ski_terrain import __version__


def _bbox(args):
    from ski_terrain.data.build import BBox

    try:
        return BBox(*(float(v) for v in args.bbox))
    except (TypeError, ValueError) as e:
        raise SystemExit(f"--bbox: {e if isinstance(e, ValueError) else 'four numbers: west south east north'}")


def _dir(args) -> Path:
    """The folder of a fetched area. The demo's is made on the spot."""
    from ski_terrain import demo
    from ski_terrain.data.build import area_dir, default_cache_root

    root = args.cache_dir or default_cache_root()
    try:
        d = demo.cached(args.name, root) if args.name == demo.AREA else area_dir(args.name, root)
    except ValueError as e:
        raise SystemExit(str(e))
    if not (d / "terrain.npz").exists():
        raise SystemExit(f"nothing called {args.name!r} in {root}/. Run: ski-terrain fetch {args.name} --bbox W S E N")
    return d


def _print(args, doc: dict, text: str) -> int:
    print(json.dumps(doc, ensure_ascii=False) if args.json else text)
    return 0


def cmd_fetch(args) -> int:
    """Run `fetch`: download an area, or with --dry-run only show its grid."""
    from ski_terrain.data import build

    bbox = _bbox(args)
    try:
        if args.dry_run:
            build.area_dir(args.name, args.cache_dir)  # is the name all right?
            g = build.plan(bbox, args.res)
            km = [round(g.nx * g.dx / 1000, 2), round(g.ny * g.dy / 1000, 2)]
            doc = {"name": args.name, "bbox_wsen": list(bbox.wsen), "crs": g.crs, "resolution_m": g.dx,
                   "grid_shape": [g.ny, g.nx], "size_km": km, "openstreetmap": args.osm}
            return _print(args, doc, f"{args.name}: {km[0]} x {km[1]} km, {g.nx} x {g.ny} points at {g.dx:g} m in {g.crs}. Nothing fetched.")
        meta = build.fetch(args.name, bbox, args.cache_dir, res=args.res, use_osm=args.osm, refresh=args.refresh)
    except (RuntimeError, ValueError) as e:
        raise SystemExit(str(e))
    folder = build.area_dir(args.name, args.cache_dir)
    found = f"{build.count(meta['runs'], 'run')}, {build.count(meta['lifts'], 'lift')}" if args.osm else "without OpenStreetMap"
    return _print(args, {**meta, "folder": str(folder)},
                  f"{folder}: {meta['z_min']:.0f}-{meta['z_max']:.0f} m, {found}\n{meta['attribution']}")


def cmd_info(args) -> int:
    """Run `info`: print the size, elevation, slope and surface of an area."""
    import numpy as np

    from ski_terrain.data.build import load_meta
    from ski_terrain.interfaces import SurfaceType
    from ski_terrain.terrain import Heightfield

    d = _dir(args)
    hf, meta = Heightfield.load(d, snow_sigma_m=args.sigma), load_meta(d)
    xmin, ymin, xmax, ymax = hf.bounds
    valid = ~hf.nodata
    z, slope = hf.node_heights()[valid], hf.slope_deg()
    p50, p90, p99 = np.percentile(slope[valid], [50, 90, 99])
    share = {t.name: float((hf.surface == int(t)).mean()) for t in SurfaceType}
    doc = {
        "name": args.name, "folder": str(d), "bbox_wsen": meta.get("bbox_wsen"), "crs": hf.crs,
        "origin_en": [hf.origin_e, hf.origin_n], "grid_shape": [hf.ny, hf.nx], "resolution_m": hf.dx,
        "bounds_local_m": [xmin, ymin, xmax, ymax], "z_min": float(z.min()), "z_max": float(z.max()),
        "slope_deg": {"mean": float(slope[valid].mean()), "p50": float(p50), "p90": float(p90), "p99": float(p99)},
        "surface_fraction": share, "attribution": meta["attribution"], "sources": meta["sources"],
    }
    lines = [
        f"{args.name}  ({d})",
        f"Grid:       {hf.nx} x {hf.ny} points at {hf.dx:g} m, {(xmax - xmin) / 1000:.2f} x {(ymax - ymin) / 1000:.2f} km, {hf.crs}",
        f"Elevation:  {z.min():.0f} .. {z.max():.0f} m",
        f"Slope:      mean {slope[valid].mean():.1f} deg, half under {p50:.1f}, 90% under {p90:.1f}, 99% under {p99:.1f}",
        "Surface:    " + ", ".join(f"{k} {v:.1%}" for k, v in share.items() if v),
    ]
    return _print(args, doc, "\n".join(lines + ([meta["attribution"]] if meta["attribution"] else [])))


def cmd_runs(args) -> int:
    """Run `runs`: print a table of the runs, and count the lifts."""
    from ski_terrain.data.build import RUNS_FILE, count, load_lifts, load_meta, load_runs, load_terrain_arrays
    from ski_terrain.data.dem import bilinear_sampler
    from ski_terrain.data.pistes import run_stats

    d = _dir(args)
    if not (d / RUNS_FILE).exists():
        raise SystemExit(f"{args.name!r} was fetched with --no-osm, so its runs and lifts aren't known. Fetch it again without --no-osm.")
    t = load_terrain_arrays(d)
    elev = bilinear_sampler(t["z"], t["x0"], t["y0"], t["dx"], t["dy"])
    runs, credit = load_runs(d), load_meta(d)["attribution"]
    rows = [{"id": r.id, "name": r.name, "difficulty": r.difficulty, "grooming": r.grooming, **run_stats(r, elev)}
            for r in runs if args.all or not r.name.startswith("Unnamed")]
    key = {"vertical": lambda r: -r["vertical_m"], "name": lambda r: r["name"].lower(),
           "length": lambda r: -r["length_m"], "slope": lambda r: -r["max_slope_deg"]}[args.sort]
    rows.sort(key=key)
    lifts = [{"id": lf.id, "name": lf.name, "type": lf.type} for lf in load_lifts(d)]
    lines = [f"{'name':<32} {'difficulty':<13} {'length m':>9} {'vert m':>7} {'mean deg':>8} {'max deg':>7}"]
    lines += [f"{r['name'][:32]:<32} {r['difficulty']:<13} {r['length_m']:9.0f} {r['vertical_m']:7.0f} "
              f"{r['mean_slope_deg']:8.1f} {r['max_slope_deg']:7.1f}" for r in rows]
    hidden = len(runs) - len(rows)
    lines.append(count(len(rows), "run") + (f" ({hidden} more without a name: add --all)" if hidden else "") + f", {count(len(lifts), 'lift')}")
    return _print(args, {"runs": rows, "lifts": lifts, "attribution": credit}, "\n".join(lines + ([credit] if credit else [])))


def cmd_map(args) -> int:
    """Run `map`: draw an area as a PNG."""
    from ski_terrain.map import draw

    out = draw(_dir(args), args.out or Path("out") / f"{args.name}.png", title=args.name, dpi=args.dpi)
    return _print(args, {"file": str(out)}, f"Wrote {out}")


def cmd_export(args) -> int:
    """Run `export`: write an area as small text files."""
    from ski_terrain.export import export_area

    out = args.out or Path("out") / args.name
    doc = export_area(_dir(args), out, args.sigma)
    return _print(args, {**doc, "folder": str(out)}, f"Wrote {out}/. If you share the files, include NOTICE.txt.")


def build_parser() -> argparse.ArgumentParser:
    """The parser for the whole command line. Each subcommand sets `func` to its cmd_ function."""
    parser = argparse.ArgumentParser(prog="ski-terrain", description="Real ski terrain from open data, for any box in the United States.")
    parser.add_argument("--version", action="version", version=__version__)
    sub = parser.add_subparsers(dest="command", metavar="<command>", required=True)

    def add(name, func, help):
        p = sub.add_parser(name, help=help, description=help)
        p.add_argument("name", help="a name for the area. One you've used before is replaced" if name == "fetch" else "a fetched area, or 'demo' for a made-up one")
        p.add_argument("--cache-dir", type=Path, default=None, help="where fetched areas are kept (default: ./cache)")
        p.add_argument("--json", action="store_true", help="print the result as JSON")
        p.set_defaults(func=func)
        return p

    p = add("fetch", cmd_fetch, "Download the elevation, trails, lifts and woods in a bounding box.")
    p.add_argument("--bbox", nargs=4, required=True, metavar=("W", "S", "E", "N"), help="west south east north, in degrees (WGS 84)")
    p.add_argument("--res", type=float, default=None, help="meters between points (default: 2, or coarser for a big box)")
    p.add_argument("--no-osm", dest="osm", action="store_false", help="elevation only, without runs, lifts and woods from OpenStreetMap")
    p.add_argument("--dry-run", action="store_true", help="show the size of the grid, and fetch nothing")
    p.add_argument("--refresh", action="store_true", help="download again instead of using earlier downloads")

    p = add("info", cmd_info, "Size, elevation, slope and surface of a fetched area.")
    p.add_argument("--sigma", type=float, default=3.0, help="snow smoothing, m (default: 3)")

    p = add("runs", cmd_runs, "The runs, with their length, vertical and steepness, and the lifts.")
    p.add_argument("--all", action="store_true", help="include runs without a name")
    p.add_argument("--sort", choices=["vertical", "name", "length", "slope"], default="vertical")

    p = add("map", cmd_map, "Draw a shaded map with the runs and lifts.")
    p.add_argument("--out", type=Path, default=None, help="default: out/<name>.png")
    p.add_argument("--dpi", type=int, default=200)

    p = add("export", cmd_export, "Write the terrain as small text files for another program.")
    p.add_argument("--out", type=Path, default=None, help="default: out/<name>/")
    p.add_argument("--sigma", type=float, default=3.0, help="snow smoothing, m (default: 3)")
    return parser


def _split_bbox(argv: list[str]) -> list[str]:
    """Also take --bbox as one argument with commas, W,S,E,N, which argparse would read as an option."""
    out: list[str] = []
    for a in argv:
        if a.startswith("--bbox="):
            out += ["--bbox", *a[7:].replace(",", " ").split()]
        elif out and out[-1] == "--bbox" and "," in a:
            out += a.replace(",", " ").split()
        else:
            out.append(a)
    return out


def main(argv: list[str] | None = None) -> int:
    """Run the command line.

    Args:
        argv: The arguments, without the program's name. None reads them from sys.argv.

    Returns:
        The exit code, 0.

    Raises:
        SystemExit: For a mistake or a failure, with the message to print, and after --help or
            --version.
    """
    args = build_parser().parse_args(_split_bbox(sys.argv[1:] if argv is None else argv))
    return int(args.func(args) or 0)


if __name__ == "__main__":
    raise SystemExit(main())
