import numpy as np
import pytest
from data_fixtures import elev, to_xy

from ski_terrain.data.trails import build_runs, parse_osm, run_stats, surface_for
from ski_terrain.interfaces import SurfaceType


@pytest.fixture
def parsed(overpass_json):
    return parse_osm(overpass_json, to_xy)


@pytest.fixture
def runs(parsed):
    return {r.name: r for r in build_runs(parsed, elev)}


def test_parse_counts(parsed):
    assert len(parsed.lifts) == 1 and parsed.lifts[0].name == "Quad"
    assert parsed.lifts[0].type == "chair_lift"
    assert len(parsed.areas) == 3  # Bowl, Alpha area, multipolygon
    assert {p.osm_id for p in parsed.pieces} == {f"way/{i}" for i in (1, 2, 3, 4, 5, 6, 7, 11)}


def test_fragments_merge_and_orient(runs):
    a = runs["Alpha"]
    assert set(a.osm_ids) >= {"way/1", "way/2", "way/3"}
    assert a.id == "osm:merged/alpha"
    # top (y=300) -> bottom (y=0), continuous, no duplicate junction points
    assert np.allclose(a.centerline[0], [0, 300], atol=0.01)
    assert np.allclose(a.centerline[-1], [0, 0], atol=0.01)
    assert len(a.centerline) == 3 + 2 + 1  # 3 + (3-1) + (2-1)
    assert np.all(np.diff(a.centerline[:, 1]) < 0)
    # length-weighted difficulty: intermediate dominates
    assert a.difficulty == "intermediate"
    # area polygon attached
    assert a.polygon is not None and "way/9" in a.osm_ids


def test_disconnected_piece_gets_suffix(runs):
    assert "Alpha (2)" in runs
    assert runs["Alpha (2)"].osm_ids == ["way/4"]


def test_reverse_drawn_way_is_flipped(runs):
    b = runs["Beta"]
    assert b.centerline[0, 1] > b.centerline[-1, 1]


def test_route_relation_names_member(runs):
    g = runs["Gamma"]
    assert g.difficulty == "advanced" and g.osm_ids == ["way/11"]


def test_unnamed_and_area_runs(runs):
    assert any(n.startswith("Unnamed easy") for n in runs)
    bowl = runs["Bowl"]
    assert bowl.id.startswith("osm:area/") and bowl.polygon is not None
    assert bowl.centerline[0, 1] > bowl.centerline[-1, 1]


def test_unique_ids(parsed):
    ids = [r.id for r in build_runs(parsed, elev)]
    assert len(ids) == len(set(ids))


@pytest.mark.parametrize(
    "grooming,gladed,diff,expected",
    [
        (None, False, "intermediate", SurfaceType.GROOMED),
        ("classic", False, "advanced", SurfaceType.GROOMED),
        ("mogul", False, "expert", SurfaceType.UNGROOMED),
        ("backcountry", False, "advanced", SurfaceType.UNGROOMED),
        ("no", False, "easy", SurfaceType.UNGROOMED),
        ("classic;mogul", False, "expert", SurfaceType.UNGROOMED),
        (None, True, "advanced", SurfaceType.UNGROOMED),
        (None, False, "freeride", SurfaceType.UNGROOMED),
        ("classic", False, "freeride", SurfaceType.GROOMED),
    ],
)
def test_surface_mapping(grooming, gladed, diff, expected):
    assert surface_for(grooming, gladed, diff) == expected


def test_run_stats(runs):
    s = run_stats(runs["Beta"], elev)
    assert s["length_m"] == pytest.approx(400, abs=0.1)
    assert s["vertical_m"] == pytest.approx(120, abs=0.1)
    assert s["mean_slope_deg"] == pytest.approx(np.degrees(np.arctan(0.3)), abs=0.05)
    assert s["max_slope_deg"] == pytest.approx(np.degrees(np.arctan(0.3)), abs=0.05)
