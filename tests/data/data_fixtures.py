"""Synthetic OSM fixtures, built in local metres and converted to lon/lat."""

import math

import numpy as np
import pytest

LAT0, LON0 = 42.0, -93.0  # nowhere in particular
M_PER_DEG_LAT = 111_320.0
M_PER_DEG_LON = 111_320.0 * math.cos(math.radians(LAT0))


def to_xy(lon, lat):
    lon = np.asarray(lon, float)
    lat = np.asarray(lat, float)
    return (lon - LON0) * M_PER_DEG_LON, (lat - LAT0) * M_PER_DEG_LAT


def geom(*pts_xy):
    return [{"lon": LON0 + x / M_PER_DEG_LON, "lat": LAT0 + y / M_PER_DEG_LAT} for x, y in pts_xy]


def way(wid, tags, *pts):
    return {"type": "way", "id": wid, "tags": tags, "geometry": geom(*pts)}


def elev(x, y):
    """The ground rises to the north: z = 1000 + 0.3 y."""
    return 1000.0 + 0.3 * np.asarray(y, float) + 0.0 * np.asarray(x, float)


@pytest.fixture
def overpass_json():
    dh = {"piste:type": "downhill"}
    elements = [
        # "Alpha": three fragments sharing endpoints, mixed directions.
        way(1, {**dh, "name": "Alpha", "piste:difficulty": "intermediate"}, (0, 300), (0, 250), (0, 200)),
        way(2, {**dh, "name": "Alpha", "piste:difficulty": "intermediate"}, (0, 100), (5, 150), (0, 200)),
        way(3, {**dh, "name": "Alpha", "piste:difficulty": "advanced"}, (0, 100), (0, 0)),
        # Disconnected "Alpha" piece -> "Alpha (2)".
        way(4, {**dh, "name": "Alpha", "piste:difficulty": "intermediate"}, (500, 300), (500, 250)),
        # "Beta" drawn bottom -> top; must be flipped.
        way(5, {**dh, "name": "Beta", "piste:difficulty": "easy", "width": "40 m"}, (200, 0), (200, 400)),
        # Unnamed connector.
        way(6, {**dh, "piste:difficulty": "easy"}, (0, 0), (200, 0)),
        # Mogul run.
        way(7, {**dh, "name": "Bumps", "piste:difficulty": "expert", "piste:grooming": "mogul"},
            (300, 400), (300, 100)),
        # Area piste, named, no matching line -> becomes its own run (ungroomed).
        way(8, {**dh, "name": "Bowl", "area": "yes", "piste:difficulty": "freeride", "piste:grooming": "no"},
            (600, 0), (700, 0), (700, 300), (600, 300), (600, 0)),
        # Area piste named Alpha -> attaches polygon to Alpha.
        way(9, {**dh, "name": "Alpha", "area": "yes", "piste:difficulty": "intermediate"},
            (-20, 0), (20, 0), (20, 300), (-20, 300), (-20, 0)),
        # Lift.
        way(10, {"aerialway": "chair_lift", "name": "Quad"}, (100, 0), (100, 400)),
        # Way with no own name, named via a route relation.
        way(11, dh, (400, 400), (400, 50)),
        {"type": "relation", "id": 100, "tags": {**dh, "type": "route", "name": "Gamma",
                                                 "piste:difficulty": "advanced"},
         "members": [{"type": "way", "ref": 11, "role": "", "geometry": geom((400, 400), (400, 50))}]},
        # Multipolygon area piste (unnamed): surface only.
        {"type": "relation", "id": 101, "tags": {**dh, "type": "multipolygon", "piste:difficulty": "easy"},
         "members": [
             {"type": "way", "ref": 50, "role": "outer", "geometry": geom((800, 0), (900, 0), (900, 100))},
             {"type": "way", "ref": 51, "role": "outer", "geometry": geom((900, 100), (800, 100), (800, 0))},
         ]},
    ]
    return {"elements": elements}
