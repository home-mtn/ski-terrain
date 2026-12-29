"""Overpass: one polite question per box, and what comes back is cut to it. Offline: the server is faked."""

import json

import numpy as np
import pytest
from data_fixtures import to_xy
from shapely.geometry import box

from ski_terrain.data import osm
from ski_terrain.data.trails import build_runs, parse_osm


class Answer:
    def __init__(self, status=200, data=None, headers=None):
        self.status_code, self.data, self.headers = status, data or {"elements": []}, headers or {}

    def json(self):
        return self.data


@pytest.fixture
def server(monkeypatch):
    """A fake Overpass: `answers` is what it says next, `asked` what it was sent, `slept` the waits."""

    class Server:
        answers, asked, slept = [], [], []

    s = Server()
    s.answers, s.asked, s.slept = [], [], []

    def post(url, data, headers, timeout):
        s.asked.append((url, data["data"], headers))
        return s.answers.pop(0)

    monkeypatch.setattr(osm.requests, "post", post)
    monkeypatch.setattr(osm.time, "sleep", s.slept.append)
    monkeypatch.delenv("SKI_TERRAIN_OVERPASS_URL", raising=False)
    monkeypatch.delenv("SKI_TERRAIN_CONTACT", raising=False)
    return s


def quiet(msg):
    pass


def test_it_says_who_is_asking_and_asks_once(server, tmp_path, monkeypatch):
    server.answers = [Answer(data={"elements": [1]})]
    for _ in range(2):  # the second time, from the cache
        assert osm.run_query("q", tmp_path / "a.json", log=quiet) == {"elements": [1]}
    assert len(server.asked) == 1
    url, query, headers = server.asked[0]
    assert url == osm.OVERPASS_URL and query == "q"
    assert headers["User-Agent"].startswith("ski-terrain/") and osm.HOME in headers["User-Agent"]
    monkeypatch.setenv("SKI_TERRAIN_CONTACT", "me@example.com")
    assert "me@example.com" in osm.user_agent()


def test_it_waits_as_long_as_its_told_and_stays_on_one_server(server, tmp_path):
    server.answers = [Answer(429, headers={"Retry-After": "42"}), Answer(504), Answer()]
    osm.run_query("q", tmp_path / "a.json", log=quiet)
    assert server.slept == [42.0, 30.0] and {a[0] for a in server.asked} == {osm.OVERPASS_URL}


def test_it_gives_up_and_keeps_nothing(server, tmp_path):
    server.answers = [Answer(429)] * 3 + [Answer(data={"elements": [], "remark": "runtime error: Query timed out"})]
    with pytest.raises(osm.OSMError, match="without --osm"):
        osm.run_query("q", tmp_path / "a.json", log=quiet)
    assert len(server.asked) == 4 and len(server.slept) == 3 and not list(tmp_path.iterdir())
    server.answers = [Answer(406)]  # refused: asking again wouldn't help
    with pytest.raises(osm.OSMError, match="406"):
        osm.run_query("q", tmp_path / "a.json", log=quiet)
    assert len(server.asked) == 5


def test_the_query_has_the_box_in_overpass_order():
    q = osm.features_query((-93.1, 42.0, -93.0, 42.1))
    assert "[bbox:42.000000,-93.100000,42.100000,-93.000000]" in q
    for what in ("piste:type", "aerialway", '"natural"="wood"', '"landuse"="forest"'):
        assert what in q


def test_trails_are_cut_at_the_edge_and_lifts_arent(overpass_json):
    whole = parse_osm(json.loads(json.dumps(overpass_json)), to_xy)
    cut = whole.clipped(box(-50, 50, 450, 250))
    for p in cut.pieces:
        assert p.xy[:, 1].min() >= 50 - 1e-6 and p.xy[:, 1].max() <= 250 + 1e-6
    assert [lf.line.tolist() for lf in cut.lifts] == [lf.line.tolist() for lf in whole.lifts]
    runs = {r.name: r for r in build_runs(cut, lambda x, y: 1000 + 0.3 * np.asarray(y, float))}
    assert "Beta" in runs and "Alpha (2)" not in runs and "Bowl" not in runs  # those two are outside
    assert runs["Beta"].centerline[:, 1].tolist() == pytest.approx([250, 50])
    same = whole.clipped(box(-1e4, -1e4, 1e4, 1e4))
    assert len(same.pieces) == len(whole.pieces) and len(same.areas) == len(whole.areas)
