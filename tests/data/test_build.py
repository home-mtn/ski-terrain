import json

import numpy as np
import pytest
from data_fixtures import elev, to_xy

from ski_terrain import sources
from ski_terrain.data.build import (
    load_lifts,
    load_runs,
    load_terrain_arrays,
    rasterize_surface,
    write_runs,
    write_surface,
    write_terrain,
)
from ski_terrain.data.dem import Grid
from ski_terrain.data.trails import build_runs, parse_osm
from ski_terrain.interfaces import Run, SurfaceType

CONTRACT_NPZ_KEYS = {"z", "x0", "y0", "dx", "dy", "crs", "origin_e", "origin_n"}


def local_grid(nx=500, ny=250, res=2.0) -> Grid:
    # local cell edges from (-100, -50); grid centered around the fixture trails
    return Grid("EPSG:32615", 500_000.0, 4_600_000.0, -100 + res / 2, -50 + res / 2, res, res, nx, ny)


def cell(g: Grid, x, y):
    return int(round((y - g.y0) / g.dy)), int(round((x - g.x0) / g.dx))


def test_rasterize_surface_row0_south_and_classes(overpass_json):
    parsed = parse_osm(overpass_json, to_xy)
    g = local_grid()
    s = rasterize_surface(parsed, g)
    assert s.dtype == np.uint8 and s.shape == g.shape
    # Beta: groomed line x=200, y 0..400, width 40 -> buffered 20 m
    assert s[cell(g, 200, 150)] == SurfaceType.GROOMED
    assert s[cell(g, 215, 150)] == SurfaceType.GROOMED
    assert s[cell(g, 230, 150)] == SurfaceType.OFF_TRAIL
    # Bumps: mogul at x=300 -> ungroomed. Row-flip check: y=350 is near the top rows.
    j, i = cell(g, 300, 350)
    assert j > g.ny // 2
    assert s[j, i] == SurfaceType.UNGROOMED
    # Bowl area polygon (ungroomed) and multipolygon (groomed)
    assert s[cell(g, 650, 150)] == SurfaceType.UNGROOMED
    assert s[cell(g, 850, 50)] == SurfaceType.GROOMED
    assert s[cell(g, 450, 150)] == SurfaceType.OFF_TRAIL


def test_groomed_wins_over_ungroomed(overpass_json):
    # Bumps (mogul, x=300) and the Gamma line (advanced, x=400) don't overlap; add a groomed cross-trail.
    from data_fixtures import way

    overpass_json["elements"].append(
        way(99, {"piste:type": "downhill", "name": "Cross", "piste:difficulty": "easy"}, (250, 250), (350, 250))
    )
    s = rasterize_surface(parse_osm(overpass_json, to_xy), local_grid())
    assert s[cell(local_grid(), 300, 250)] == SurfaceType.GROOMED
    assert s[cell(local_grid(), 300, 320)] == SurfaceType.UNGROOMED


def test_terrain_npz_contract_roundtrip(tmp_path):
    g = local_grid(nx=7, ny=5)
    z = np.arange(35, dtype=np.float64).reshape(5, 7)
    surf = np.ones((5, 7), np.uint8)
    p = tmp_path / "terrain.npz"
    write_terrain(p, z, g)
    assert load_terrain_arrays(tmp_path)["surface"] is None
    write_surface(tmp_path / "surface.npz", surf, sources.OSM)

    with np.load(p, allow_pickle=False) as f:
        assert set(f.files) == CONTRACT_NPZ_KEYS
        assert f["z"].dtype == np.float32 and f["z"].shape == (5, 7)
        for k in ("x0", "y0", "dx", "dy", "origin_e", "origin_n"):
            assert f[k].shape == () and f[k].dtype == np.float64
        assert str(f["crs"]) == "EPSG:32615"

    t = load_terrain_arrays(tmp_path)
    assert t["surface"].dtype == np.uint8 and (t["surface"] == 1).all()
    assert t["z"][0, 0] == 0 and t["z"][4, 6] == 34  # row order preserved
    assert t["x0"] == g.x0 and t["dy"] == g.dy and t["origin_n"] == g.origin_n
    assert isinstance(t["crs"], str) and isinstance(t["x0"], float)


def test_runs_json_contract_roundtrip(tmp_path, overpass_json):
    parsed = parse_osm(overpass_json, to_xy)
    runs = build_runs(parsed, elev)
    write_runs(tmp_path / "runs.json", runs, parsed.lifts, sources.OSM)

    doc = json.loads((tmp_path / "runs.json").read_text())
    assert set(doc) == {"attribution", "license", "license_url", "runs", "lifts"}
    assert "OpenStreetMap" in doc["attribution"] and doc["license"] == "ODbL-1.0"
    for r in doc["runs"]:
        assert set(r) == {"id", "name", "difficulty", "grooming", "centerline", "polygon", "osm_ids"}
        assert all(len(pt) == 2 for pt in r["centerline"])
    assert set(doc["lifts"][0]) == {"id", "name", "type", "line"}

    loaded = load_runs(tmp_path)
    assert all(isinstance(r, Run) for r in loaded)
    by = {r.name: r for r in loaded}
    orig = {r.name: r for r in runs}
    assert by.keys() == orig.keys()
    for name, r in by.items():
        np.testing.assert_allclose(r.centerline, orig[name].centerline, atol=1e-3)
        assert r.centerline.shape[1] == 2 and r.centerline.dtype == np.float64
        assert r.id == orig[name].id and r.difficulty == orig[name].difficulty
        assert r.osm_ids == orig[name].osm_ids
        assert (r.polygon is None) == (orig[name].polygon is None)
    lifts = load_lifts(tmp_path)
    assert lifts[0].name == "Quad" and lifts[0].line.shape == (2, 2)


def test_forest_polygons_become_trees_but_trails_win(overpass_json):
    from data_fixtures import way

    from ski_terrain.data.trails import parse_forests

    forest = {"elements": [
        way(200, {"natural": "wood"}, (100, 50), (300, 50), (300, 350), (100, 350), (100, 50)),
        way(201, {"landuse": "forest", "piste:type": "downhill"}, (0, 0), (1, 0), (1, 1), (0, 0)),  # a trail
        way(202, {"natural": "wood"}, (0, 0), (50, 50)),  # not closed: ignored
    ]}
    parsed = parse_osm(overpass_json, to_xy)
    parsed.forests = parse_forests(forest, to_xy)
    assert len(parsed.forests) == 1
    g = local_grid()
    s = rasterize_surface(parsed, g)
    assert s[cell(g, 150, 200)] == SurfaceType.TREES
    assert s[cell(g, 200, 200)] == SurfaceType.GROOMED  # Beta runs through the wood
    assert s[cell(g, 300, 200)] == SurfaceType.UNGROOMED  # so does Bumps
    assert s[cell(g, 450, 200)] == SurfaceType.OFF_TRAIL
    assert parsed.shifted(10, 0).forests[0].bounds[0] == pytest.approx(parsed.forests[0].bounds[0] + 10)
