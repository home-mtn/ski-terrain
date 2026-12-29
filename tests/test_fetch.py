"""From a box to files, and who each file belongs to. Offline: the elevation and OpenStreetMap are faked."""

import json

import numpy as np
import pytest
import rasterio
from affine import Affine
from pyproj import Transformer
from synthetic_hill import make_demo

from ski_terrain.cli import main
from ski_terrain.data import BBox, build, fetch, load_lifts, load_runs, load_terrain_arrays, osm
from ski_terrain.export import export_area, load_export
from ski_terrain.interfaces import SurfaceType
from ski_terrain.terrain import Heightfield

BOX = BBox(-93.02, 42.0, -93.0, 42.02)  # nowhere in particular


def quiet(msg):
    pass


@pytest.fixture
def world(monkeypatch):
    """Ground that rises to the north, a run down the middle, and a wood. Counts what's downloaded."""
    got = {"dem": 0, "osm": 0}

    def dem(lonlat, out, src_res=2, refresh=False):
        if out.exists() and not refresh:
            return out
        got["dem"] += 1
        w, s, e, n = Transformer.from_crs("EPSG:4326", "EPSG:5070", always_xy=True).transform_bounds(*lonlat, densify_pts=21)
        rows, cols = int((n - s) / 10) + 2, int((e - w) / 10) + 2
        z = np.repeat(1000 + 0.2 * 10 * np.arange(rows)[::-1, None], cols, axis=1).astype(np.float32)
        with rasterio.open(out, "w", driver="GTiff", height=rows, width=cols, count=1, dtype="float32", crs="EPSG:5070",
                           transform=Affine(10, 0, w, 0, -10, n), nodata=np.nan) as ds:
            ds.write(z, 1)
        return out

    def way(id, tags, *pts):
        return {"type": "way", "id": id, "tags": tags, "geometry": [{"lon": x, "lat": y} for x, y in pts]}

    def query(q, cache_file, refresh=False, **kw):
        got["osm"] += 1
        return {"osm3s": {"timestamp_osm_base": "2026-01-01T00:00:00Z"}, "elements": [
            way(1, {"piste:type": "downhill", "name": "Long Way", "piste:difficulty": "easy"}, (-93.01, 42.005), (-93.01, 42.5)),
            way(2, {"aerialway": "chair_lift", "name": "Chair"}, (-93.008, 42.005), (-93.008, 42.015)),
            way(3, {"natural": "wood"}, (-93.019, 42.001), (-93.015, 42.001), (-93.015, 42.019), (-93.019, 42.019), (-93.019, 42.001)),
        ]}

    monkeypatch.setattr(build.demmod, "fetch_3dep_dem", dem)
    monkeypatch.setattr(osm, "run_query", query)
    return got


def test_a_box_becomes_ground_runs_and_woods(world, tmp_path):
    meta = fetch("hill", BOX, tmp_path, res=10, use_osm=True, log=quiet)
    d = tmp_path / "hill"
    t = load_terrain_arrays(d)
    assert meta["grid_shape"] == list(t["z"].shape) == list(t["surface"].shape) and t["dx"] == 10
    assert t["z"][5].mean() < t["z"][-5].mean()  # row 0 is the south
    (run,), (lift,) = load_runs(d), load_lifts(d)
    assert run.name == "Long Way" and lift.name == "Chair"
    top, bottom = run.centerline[0], run.centerline[-1]
    assert top[1] > bottom[1] and top[1] <= t["z"].shape[0] * 10  # downhill, and cut at the edge of the ground
    assert {int(v) for v in np.unique(t["surface"])} == {0, 1, 3}
    assert meta["runs"] == 1 and meta["osm_timestamp"].startswith("2026") and meta["bbox_wsen"] == list(BOX.wsen)


def test_openstreetmap_stays_out_of_the_elevation_files_and_is_credited(world, tmp_path):
    fetch("hill", BOX, tmp_path, res=10, use_osm=True, log=quiet)
    fetch("bare", BOX, tmp_path, res=10, log=quiet)
    hill, bare = tmp_path / "hill", tmp_path / "bare"
    with np.load(hill / "terrain.npz") as a, np.load(bare / "terrain.npz") as b:
        assert set(a.files) == set(b.files) == {"z", "x0", "y0", "dx", "dy", "crs", "origin_e", "origin_n"}
        assert all(np.array_equal(a[k], b[k], equal_nan=k == "z") for k in a.files)  # the same with it as without
    with np.load(hill / "surface.npz") as s:
        assert "OpenStreetMap" in str(s["attribution"]) and str(s["license"]) == "ODbL-1.0"
        assert "opendatacommons.org" in str(s["license_url"])

    export_area(hill, tmp_path / "x")
    export_area(bare, tmp_path / "y")
    assert (tmp_path / "x" / "coef.b64.txt").read_text() == (tmp_path / "y" / "coef.b64.txt").read_text()
    for folder, record, files in ((hill, "meta.json", ["runs.json", "surface.npz"]), (tmp_path / "x", "terrain.json", ["surface.b64.txt"])):
        doc = json.loads((folder / record).read_text(encoding="utf-8"))
        by = {s["id"]: s for s in doc["sources"]}
        assert by["openstreetmap"]["files"] == files and by["openstreetmap"]["license"] == "ODbL-1.0"
        assert "© OpenStreetMap contributors" in doc["attribution"]
        notice = (folder / "NOTICE.txt").read_text(encoding="utf-8")
        assert "openstreetmap.org/copyright" in notice and "opendatacommons.org/licenses/odbl" in notice
        assert all(f in notice for f in files)
    for folder in (bare, tmp_path / "y"):
        assert not any("OpenStreetMap" in f.read_text(encoding="utf-8") for f in folder.iterdir() if f.suffix in (".json", ".txt"))
    meta = json.loads((bare / "meta.json").read_text(encoding="utf-8"))
    assert meta["runs"] is None and meta["lifts"] is None  # not looked for, which isn't the same as none
    with pytest.raises(SystemExit, match="-93.02 42.0 -93.0 42.02 --res 10 --osm"):
        main(["runs", "bare", "--cache-dir", str(tmp_path)])
    assert load_runs(bare) == [] and load_terrain_arrays(bare)["surface"] is None


def test_fetching_again_without_it_leaves_nothing_of_it(world, tmp_path):
    fetch("hill", BOX, tmp_path, res=10, use_osm=True, log=quiet)
    fetch("hill", BOX, tmp_path, res=10, log=quiet)
    assert not (tmp_path / "hill" / "runs.json").exists() and not (tmp_path / "hill" / "surface.npz").exists()


def test_a_name_used_for_another_box_gets_the_other_boxs_ground(world, tmp_path):
    fetch("hill", BOX, tmp_path, res=10, log=quiet)
    fetch("hill", BOX, tmp_path, res=10, log=quiet)
    assert world["dem"] == 1  # the same box again: from the cache
    fetch("hill", BBox(-93.05, 42.0, -93.03, 42.02), tmp_path, res=10, log=quiet)
    assert world["dem"] == 2


def test_a_failed_fetch_leaves_the_last_good_one(world, tmp_path, monkeypatch):
    fetch("hill", BOX, tmp_path, res=10, use_osm=True, log=quiet)
    before = {f.name: f.read_bytes() for f in (tmp_path / "hill").iterdir() if f.is_file()}

    def down(*a, **k):
        raise osm.OSMError("down")

    monkeypatch.setattr(osm, "run_query", down)
    with pytest.raises(osm.OSMError):
        fetch("hill", BBox(-93.05, 42.0, -93.03, 42.02), tmp_path, res=10, use_osm=True, log=quiet)
    assert {f.name: f.read_bytes() for f in (tmp_path / "hill").iterdir() if f.is_file()} == before


@pytest.mark.parametrize("box, why", [
    ((42.0, -93.1, 42.1, -93.0), "west south east north"),  # latitude first
    ((-93.0, 42.0, -93.1, 42.1), "less than east"),
    ((float("nan"), 42.0, -93.0, 42.1), "four numbers"),
])
def test_a_wrong_box_is_refused(box, why):
    with pytest.raises(ValueError, match=why):
        BBox(*box)


def test_the_grid_fits_the_box_and_a_big_box_gets_a_coarser_one():
    small, big = build.plan(BOX), build.plan(BBox(-93.1, 42.0, -93.0, 42.1))
    assert small.dx == 2 and small.crs == "EPSG:32615"
    assert big.dx > 2 and big.nx * big.ny <= build.MAX_NODES
    with pytest.raises(ValueError, match="smaller box"):
        build.plan(BBox(-94.0, 42.0, -93.0, 43.0))
    with pytest.raises(ValueError, match="smaller box"):
        build.plan(BBox(-93.1, 42.0, -93.0, 42.1), res=1)
    assert BBox(10.0, -44.1, 10.1, -44.0).epsg == 32732


def test_an_export_reads_back_as_the_same_ground(world, tmp_path):
    fetch("hill", BOX, tmp_path, res=10, use_osm=True, log=quiet)
    doc = export_area(tmp_path / "hill", tmp_path / "x")
    a, b = Heightfield.load(tmp_path / "hill"), load_export(tmp_path / "x")
    rng = np.random.default_rng(0)
    for x, y in zip(rng.uniform(0, a.bounds[2], 50), rng.uniform(0, a.bounds[3], 50)):
        assert b.sample(x, y)[0] == pytest.approx(a.sample(x, y)[0], abs=0.01)
    assert np.array_equal(a.surface, b.surface) and doc["surface_codes"]["TREES"] == SurfaceType.TREES
    text = (tmp_path / "x" / "terrain.json").read_text()
    for where in ("hill", "-93", "32615", "Long Way", "4649", "4650"):
        assert where not in text, where


def test_the_command_line_prints_one_json_document(world, tmp_path, capsys):
    at = ["--cache-dir", str(tmp_path), "--json"]
    assert main(["fetch", "hill", "--bbox", "-93.02,42.0,-93.0,42.02", "--res", "10", "--dry-run", *at]) == 0
    assert json.loads(capsys.readouterr().out)["bbox_wsen"] == list(BOX.wsen) and world == {"dem": 0, "osm": 0}
    assert not (tmp_path / "hill").exists()
    assert main(["fetch", "hill", "--bbox", "-93.02", "42.0", "-93.0", "42.02", "--res", "10", "--osm", *at]) == 0
    out = capsys.readouterr()
    assert json.loads(out.out)["runs"] == 1 and "[1/3]" in out.err
    for command in (["info", "hill"], ["runs", "hill"], ["map", "hill", "--dpi", "40", "--out", str(tmp_path / "m.png")],
                    ["export", "hill", "--out", str(tmp_path / "x")], ):
        assert main([*command, *at]) == 0
        json.loads(capsys.readouterr().out)
    assert (tmp_path / "m.png").stat().st_size > 1000


def test_nothing_is_asked_of_openstreetmap_unless_told_to(world, tmp_path, capsys):
    at = ["--cache-dir", str(tmp_path), "--json"]
    assert main(["fetch", "hill", "--bbox", "-93.02,42.0,-93.0,42.02", "--res", "10", *at]) == 0
    meta = json.loads(capsys.readouterr().out)
    assert world == {"dem": 1, "osm": 0} and [s["id"] for s in meta["sources"]] == ["usgs-3dep"]
    assert main(["info", "hill", *at]) == 0
    assert json.loads(capsys.readouterr().out)["surface_fraction"] is None  # not known, so not "all off-trail"


def test_demo_and_elevation_only_areas_can_be_drawn(world, tmp_path):
    make_demo(tmp_path)
    fetch("bare", BOX, tmp_path, res=10, log=quiet)
    for name in ("demo", "bare"):
        out = tmp_path / f"{name}.png"
        assert main(["map", name, "--cache-dir", str(tmp_path), "--dpi", "40", "--out", str(out)]) == 0
        assert out.stat().st_size > 0


@pytest.mark.parametrize("argv", [
    ["info", "nowhere"], ["info", "../up"], ["fetch", "a/b", "--bbox", "-93.02,42,-93,42.02", "--dry-run"],
    ["fetch", "hill", "--bbox", "42,-93.02,42.02,-93"],
])
def test_mistakes_end_with_a_reason_and_not_a_traceback(argv, tmp_path):
    with pytest.raises(SystemExit) as e:
        main([*argv, "--cache-dir", str(tmp_path)])
    assert e.value.code not in (0, None)
