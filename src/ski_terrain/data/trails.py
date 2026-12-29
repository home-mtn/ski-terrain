"""Turn an Overpass response into trails, lifts and woods.

`parse_osm` extracts trails and lifts, and `parse_forests` extracts woods. `build_runs` then merges
the trail pieces into runs, ordered top to bottom.

Definitions:
    OpenStreetMap (OSM): A free map of the world that anyone can edit.
    Overpass API: A web service for searching OpenStreetMap data.
    Tag: A key and value that describe an OSM element, such as piste:difficulty=easy.
    Way: An OSM line or outline, stored as an ordered list of points.
    Relation: An OSM element that groups ways and other elements together.
    Multipolygon: An area with one or more outlines, which can have holes.
    Piste: A ski trail. OSM uses this word in its tags.
    Glade: A ski run through trees that have been thinned out.
    Aerialway: The OSM tag for ski lifts, gondolas and other transport on an overhead cable.
    Polyline: A line made of connected straight segments.
"""

from __future__ import annotations

import re
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from typing import Callable

import numpy as np
from shapely.geometry import LineString, MultiPolygon, Polygon
from shapely.ops import unary_union

from ski_terrain.interfaces import Run, SurfaceType

ToXY = Callable[[np.ndarray, np.ndarray], tuple[np.ndarray, np.ndarray]]
Elev = Callable[[np.ndarray, np.ndarray], np.ndarray]

UNGROOMED_GROOMING = {"mogul", "backcountry", "no"}
UNGROOMED_DIFFICULTY_IF_UNTAGGED = {"freeride", "extreme"}
DEFAULT_WIDTH_M = {
    "novice": 40.0,
    "easy": 35.0,
    "intermediate": 30.0,
    "advanced": 25.0,
    "expert": 20.0,
    "freeride": 20.0,
    "extreme": 15.0,
    "unknown": 25.0,
}
DIFFICULTY_RANK = {
    "novice": 0, "easy": 1, "intermediate": 2, "advanced": 3,
    "expert": 4, "freeride": 5, "extreme": 6, "unknown": -1,
}


# --------------------------------------------------------------------------- #
# Parsed OSM features
# --------------------------------------------------------------------------- #


@dataclass
class TrailProps:
    """Trail attributes parsed from OSM tags.

    Attributes:
        name: piste:name, falling back to name. None if neither is set.
        difficulty: piste:difficulty in lowercase, or "unknown".
        grooming: piste:grooming, or None if untagged.
        gladed: True if gladed or piste:gladed is "yes".
        width: Leading number in piste:width or width, in meters. None if there isn't one.
    """

    name: str | None
    difficulty: str
    grooming: str | None
    gladed: bool
    width: float | None

    @property
    def surface(self) -> SurfaceType:
        """Surface implied by these tags. See `surface_for`."""
        return surface_for(self.grooming, self.gladed, self.difficulty)


@dataclass
class Piece:
    """A downhill trail mapped as a single OSM way.

    Attributes:
        osm_id: OSM id, such as "way/123".
        props: Trail attributes.
        xy: (N, 2) points in meters, in OSM order.
    """

    osm_id: str
    props: TrailProps
    xy: np.ndarray

    @property
    def length(self) -> float:
        """Horizontal length in meters."""
        return polyline_length(self.xy)


@dataclass
class TrailArea:
    """A downhill trail mapped as an area.

    Attributes:
        osm_id: OSM id, such as "relation/123".
        props: Trail attributes.
        polygon: Outline in meters.
    """

    osm_id: str
    props: TrailProps
    polygon: Polygon | MultiPolygon


@dataclass
class Lift:
    """A lift, from an OSM way with an aerialway tag.

    Attributes:
        id: Stable id, such as "osm:way/123".
        name: Name of the lift, or None.
        type: Value of the aerialway tag, such as "chair_lift".
        line: (N, 2) points in meters, in OSM order.
    """

    id: str
    name: str | None
    type: str
    line: np.ndarray


@dataclass
class ParsedOSM:
    """Features parsed from an Overpass response, in one coordinate system.

    Attributes:
        pieces: Trails mapped as lines.
        areas: Trails mapped as areas.
        lifts: Lifts.
        forests: Polygons of woods. These can extend far beyond the bounding box.
    """

    pieces: list[Piece] = field(default_factory=list)
    areas: list[TrailArea] = field(default_factory=list)
    lifts: list[Lift] = field(default_factory=list)
    forests: list = field(default_factory=list)

    def shifted(self, dx: float, dy: float) -> "ParsedOSM":
        """Return a copy with every feature moved.

        Args:
            dx: Offset east in meters.
            dy: Offset north in meters.

        Returns:
            The shifted copy.
        """
        from shapely.affinity import translate

        off = np.array([dx, dy])
        return ParsedOSM(
            pieces=[Piece(p.osm_id, p.props, p.xy + off) for p in self.pieces],
            areas=[TrailArea(a.osm_id, a.props, translate(a.polygon, dx, dy)) for a in self.areas],
            lifts=[Lift(lf.id, lf.name, lf.type, lf.line + off) for lf in self.lifts],
            forests=[translate(f, dx, dy) for f in self.forests],
        )

    def clipped(self, bounds: Polygon) -> "ParsedOSM":
        """Return a copy with trails clipped to an area.

        Overpass returns whole trails even if only part of one is in the box, and we have no elevation for
        the rest. A trail that leaves the area and comes back becomes several pieces. Lifts that touch the
        area are kept whole, and woods aren't clipped.

        Args:
            bounds: Area to keep.

        Returns:
            The clipped copy.
        """
        pieces = []
        for p in self.pieces:
            inside = LineString(p.xy).intersection(bounds)
            for g in getattr(inside, "geoms", [inside]):
                if g.geom_type == "LineString" and g.length > 0:
                    pieces.append(p if g.equals(LineString(p.xy)) else Piece(p.osm_id, p.props, np.asarray(g.coords)))
        areas = []
        for a in self.areas:
            polys = [g for g in getattr(a.polygon.intersection(bounds), "geoms", [a.polygon.intersection(bounds)])
                     if g.geom_type == "Polygon" and g.area > 0]
            if polys:
                areas.append(TrailArea(a.osm_id, a.props, polys[0] if len(polys) == 1 else MultiPolygon(polys)))
        lifts = [lf for lf in self.lifts if LineString(lf.line).intersects(bounds)]
        return ParsedOSM(pieces, areas, lifts, self.forests)


def surface_for(grooming: str | None, gladed: bool, difficulty: str) -> SurfaceType:
    """Decide whether a trail is groomed, based on its OSM tags.

    Gladed trails count as ungroomed. Otherwise the grooming tag decides. If there isn't one, freeride
    and extreme trails count as ungroomed and everything else as groomed.

    Args:
        grooming: piste:grooming value, which can be a semicolon-separated list, or None.
        gladed: Whether the trail is gladed.
        difficulty: piste:difficulty value.

    Returns:
        GROOMED or UNGROOMED.

    Example:
        >>> surface_for("classic;mogul", False, "expert").name
        'UNGROOMED'
        >>> surface_for(None, False, "easy").name == "GROOMED"
        True
    """
    if gladed:
        return SurfaceType.UNGROOMED
    if grooming:
        values = {v.strip().lower() for v in grooming.split(";")}
        if values & UNGROOMED_GROOMING:
            return SurfaceType.UNGROOMED
        return SurfaceType.GROOMED
    if difficulty in UNGROOMED_DIFFICULTY_IF_UNTAGGED:
        return SurfaceType.UNGROOMED
    return SurfaceType.GROOMED


def _parse_width(v: str | None) -> float | None:
    if not v:
        return None
    m = re.match(r"\s*([0-9]+(?:\.[0-9]+)?)", v)
    return float(m.group(1)) if m else None


def _props(tags: dict, fallback: dict | None = None) -> TrailProps:
    fb = fallback or {}

    def get(k):
        return tags.get(k) if tags.get(k) is not None else fb.get(k)

    name = get("piste:name") or get("name")
    diff = (get("piste:difficulty") or "unknown").strip().lower()
    gladed = (get("gladed") or "").lower() == "yes" or (get("piste:gladed") or "").lower() == "yes"
    return TrailProps(
        name=name.strip() if name else None,
        difficulty=diff,
        grooming=get("piste:grooming"),
        gladed=gladed,
        width=_parse_width(get("piste:width") or get("width")),
    )


def _project(coords: list[dict], to_xy: ToXY) -> np.ndarray:
    lon = np.array([p["lon"] for p in coords if p], float)
    lat = np.array([p["lat"] for p in coords if p], float)
    x, y = to_xy(lon, lat)
    return np.column_stack([x, y])


def _is_closed(xy: np.ndarray) -> bool:
    return len(xy) >= 4 and np.allclose(xy[0], xy[-1])


def _rings_to_polygon(outer: list[np.ndarray], inner: list[np.ndarray]) -> Polygon | MultiPolygon | None:
    """Join the member ways of a multipolygon into one shape. Rings can be split across ways."""
    from shapely.ops import linemerge, polygonize

    def rings(parts):
        lines = [LineString(p) for p in parts if len(p) >= 2]
        if not lines:
            return []
        merged = linemerge(lines)
        return list(polygonize(merged))

    outers = rings(outer)
    if not outers:
        return None
    shape = unary_union(outers)
    holes = rings(inner)
    if holes:
        shape = shape.difference(unary_union(holes))
    return shape if not shape.is_empty else None


def _is_forest(tags: dict) -> bool:
    return tags.get("natural") == "wood" or tags.get("landuse") == "forest"


def parse_forests(data: dict, to_xy: ToXY) -> list:
    """Extract woods (natural=wood and landuse=forest) from an Overpass response.

    Args:
        data: Overpass JSON from an `out tags geom` query.
        to_xy: Function that projects lon and lat arrays to x and y in meters.

    Returns:
        Shapely polygons. Woods that are also tagged as a trail are skipped.
    """
    out = []
    for el in data.get("elements", []):
        tags = el.get("tags", {})
        if not _is_forest(tags) or tags.get("piste:type"):
            continue
        if el["type"] == "way" and el.get("geometry"):
            xy = _project(el["geometry"], to_xy)
            if _is_closed(xy):
                poly = Polygon(xy)
                out.append(poly if poly.is_valid else poly.buffer(0))
        elif el["type"] == "relation":
            members = [m for m in el.get("members", []) if m.get("type") == "way" and m.get("geometry")]
            outer = [_project(m["geometry"], to_xy) for m in members if m.get("role", "outer") in ("outer", "")]
            inner = [_project(m["geometry"], to_xy) for m in members if m.get("role") == "inner"]
            poly = _rings_to_polygon(outer, inner)
            if poly is not None:
                out.append(poly)
    return [p for p in out if not p.is_empty]


def parse_osm(data: dict, to_xy: ToXY) -> ParsedOSM:
    """Extract downhill trails and lifts from an Overpass response.

    Trails that are missing a name or other tags inherit them from the relation they belong to.

    Args:
        data: Overpass JSON from an `out tags geom` query.
        to_xy: Function that projects lon and lat arrays to x and y in meters.

    Returns:
        The trails and lifts. `forests` is left empty. Use `parse_forests` for those.
    """
    out = ParsedOSM()
    elements = data.get("elements", [])
    ways = {e["id"]: e for e in elements if e["type"] == "way"}

    # Route relations lend name/difficulty to member ways that lack them.
    inherited: dict[int, dict] = {}
    for el in elements:
        tags = el.get("tags", {})
        if el["type"] != "relation" or tags.get("piste:type") != "downhill":
            continue
        if tags.get("type") == "multipolygon":
            outer = [_project(m["geometry"], to_xy) for m in el.get("members", [])
                     if m.get("type") == "way" and m.get("geometry") and m.get("role", "outer") in ("outer", "")]
            inner = [_project(m["geometry"], to_xy) for m in el.get("members", [])
                     if m.get("type") == "way" and m.get("geometry") and m.get("role") == "inner"]
            poly = _rings_to_polygon(outer, inner)
            if poly is not None:
                out.areas.append(TrailArea(f"relation/{el['id']}", _props(tags), poly))
            continue
        # route / piste / site relation: pass tags to members
        for m in el.get("members", []):
            if m.get("type") != "way":
                continue
            inherited.setdefault(m["ref"], {}).update({k: v for k, v in tags.items() if k != "type"})
            if m["ref"] not in ways and m.get("geometry"):
                # member way not returned on its own (not tagged as trail): synthesize it
                ways[m["ref"]] = {"type": "way", "id": m["ref"], "tags": {"piste:type": "downhill"},
                                  "geometry": m["geometry"]}

    for wid, el in ways.items():
        tags = el.get("tags", {})
        geom = el.get("geometry")
        if not geom:
            continue
        xy = _project(geom, to_xy)
        if len(xy) < 2:
            continue
        if "aerialway" in tags and tags.get("piste:type") != "downhill":
            out.lifts.append(Lift(f"osm:way/{wid}", tags.get("name"), tags["aerialway"], xy))
            continue
        if tags.get("piste:type") != "downhill":
            continue
        props = _props(tags, inherited.get(wid))
        if _is_closed(xy) and tags.get("area") == "yes":
            poly = Polygon(xy)
            if not poly.is_valid:
                poly = poly.buffer(0)
            out.areas.append(TrailArea(f"way/{wid}", props, poly))
        else:
            out.pieces.append(Piece(f"way/{wid}", props, xy))
    return out


# --------------------------------------------------------------------------- #
# Geometry helpers
# --------------------------------------------------------------------------- #


def polyline_length(xy: np.ndarray) -> float:
    """Compute the length of a polyline.

    Args:
        xy: (N, 2) points.

    Returns:
        Length in the units of `xy`, or 0 if there are fewer than two points.
    """
    return float(np.sum(np.hypot(*np.diff(xy, axis=0).T))) if len(xy) > 1 else 0.0


def resample_polyline(xy: np.ndarray, step: float) -> tuple[np.ndarray, np.ndarray]:
    """Resample a polyline at even spacing.

    Args:
        xy: (N, 2) points in meters.
        step: Spacing in meters. The last segment can be shorter.

    Returns:
        (points, distances), where `distances` is how far each point is along the line. A zero-length
        line returns a single point.

    Example:
        >>> import numpy as np
        >>> resample_polyline(np.array([[0.0, 0.0], [25.0, 0.0]]), 10.0)[1].tolist()
        [0.0, 10.0, 20.0, 25.0]
    """
    seg = np.hypot(*np.diff(xy, axis=0).T)
    s = np.concatenate([[0.0], np.cumsum(seg)])
    if s[-1] == 0:
        return xy[:1].copy(), np.zeros(1)
    ss = np.arange(0.0, s[-1], step)
    ss = np.append(ss, s[-1])
    return np.column_stack([np.interp(ss, s, xy[:, 0]), np.interp(ss, s, xy[:, 1])]), ss


def _key(p: np.ndarray, tol: float) -> tuple[int, int]:
    return (int(round(p[0] / tol)), int(round(p[1] / tol)))


def chain_pieces(pieces: list[Piece], tol: float = 0.5) -> list[list[tuple[Piece, bool]]]:
    """Join pieces that share endpoints into chains.

    This is greedy: each chain starts with the longest unused piece and keeps adding the longest piece
    that fits either end. Leftover branches become separate chains.

    Args:
        pieces: Pieces to join.
        tol: Approximate distance within which endpoints match, in meters.

    Returns:
        List of chains. Each chain is an ordered list of (piece, reversed) pairs.
    """
    unused = set(range(len(pieces)))
    chains = []
    while unused:
        seed = max(unused, key=lambda k: pieces[k].length)
        unused.discard(seed)
        chain: list[tuple[Piece, bool]] = [(pieces[seed], False)]

        def ends():
            first, rev = chain[0]
            head = first.xy[-1] if rev else first.xy[0]
            last, rev2 = chain[-1]
            tail = last.xy[0] if rev2 else last.xy[-1]
            return head, tail

        grew = True
        while grew:
            grew = False
            head, tail = ends()
            # extend tail: piece start == tail (forward) or piece end == tail (reversed)
            cands = []
            for k in unused:
                p = pieces[k]
                if _key(p.xy[0], tol) == _key(tail, tol):
                    cands.append((p.length, k, False))
                elif _key(p.xy[-1], tol) == _key(tail, tol):
                    cands.append((p.length, k, True))
            if cands:
                _, k, rev = max(cands)
                unused.discard(k)
                chain.append((pieces[k], rev))
                grew = True
                continue
            cands = []
            for k in unused:
                p = pieces[k]
                if _key(p.xy[-1], tol) == _key(head, tol):
                    cands.append((p.length, k, False))
                elif _key(p.xy[0], tol) == _key(head, tol):
                    cands.append((p.length, k, True))
            if cands:
                _, k, rev = max(cands)
                unused.discard(k)
                chain.insert(0, (pieces[k], rev))
                grew = True
        chains.append(chain)
    return chains


def chain_xy(chain: list[tuple[Piece, bool]]) -> np.ndarray:
    """Merge a chain into a single polyline.

    Args:
        chain: Chain from `chain_pieces`.

    Returns:
        (N, 2) points, with shared endpoints included only once.
    """
    parts = []
    for i, (p, rev) in enumerate(chain):
        xy = p.xy[::-1] if rev else p.xy
        parts.append(xy if i == 0 else xy[1:])
    return np.vstack(parts)


def _weighted_mode(values_weights: list[tuple[object, float]]):
    c: Counter = Counter()
    for v, w in values_weights:
        c[v] += w
    return c.most_common(1)[0][0] if c else None


def orient_top_to_bottom(xy: np.ndarray, elev: Elev | None) -> np.ndarray:
    """Reverse a line if it runs uphill.

    Args:
        xy: (N, 2) points.
        elev: Elevation function elev(x, y). None returns the line unchanged.

    Returns:
        The line, starting from its higher end.
    """
    if elev is None or len(xy) < 2:
        return xy
    z = np.asarray(elev(xy[[0, -1], 0], xy[[0, -1], 1]), float)
    if np.all(np.isfinite(z)) and z[0] < z[-1]:
        return xy[::-1].copy()
    return xy


def _slug(name: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", name.lower()).strip("-")


def _largest_polygon(shape) -> Polygon:
    if isinstance(shape, MultiPolygon):
        return max(shape.geoms, key=lambda g: g.area)
    return shape


def build_runs(parsed: ParsedOSM, elev: Elev | None = None, tol: float = 0.5) -> list[Run]:
    """Merge trail pieces into runs.

    OSM often splits a run into several ways. This function puts them back together:

    - Pieces with the same name (ignoring case) are chained end to end. If they form more than one
      chain, the longest keeps the name and the others become "Name (2)", "Name (3)" and so on.
    - Unnamed pieces are chained by difficulty and called "Unnamed <difficulty> #k".
    - A named area becomes the outline of the nearest run with the same name. If several areas match
      one run, the largest is used.
    - A named area with no matching run becomes a run of its own. Its centerline is a straight line
      from the highest to the lowest point of the outline, and its id starts with "osm:area/". This
      requires `elev`.
    - Unnamed areas are skipped.

    Args:
        parsed: Trails in local meters.
        elev: Elevation function elev(x, y). None keeps lines in their OSM direction.
        tol: Approximate distance within which endpoints match, in meters.

    Returns:
        The runs, each with a unique id.
    """
    groups: dict[tuple, list[Piece]] = defaultdict(list)
    display: dict[tuple, str] = {}
    for p in parsed.pieces:
        if p.props.name:
            key = ("named", p.props.name.lower())
            display.setdefault(key, p.props.name)
        else:
            key = ("unnamed", p.props.difficulty)
        groups[key].append(p)

    runs: list[Run] = []
    unnamed_counter: Counter = Counter()
    for key, pieces in groups.items():
        chains = sorted(chain_pieces(pieces, tol), key=lambda c: -sum(p.length for p, _ in c))
        for ci, chain in enumerate(chains):
            xy = orient_top_to_bottom(chain_xy(chain), elev)
            members = [p for p, _ in chain]
            diff = _weighted_mode([(p.props.difficulty, p.length) for p in members]) or "unknown"
            groom = _weighted_mode([(p.props.grooming, p.length) for p in members])
            osm_ids = [p.osm_id for p in members]
            if key[0] == "named":
                name = display[key] + (f" ({ci + 1})" if ci > 0 else "")
                rid = f"osm:{osm_ids[0]}" if len(members) == 1 else f"osm:merged/{_slug(name)}"
            else:
                unnamed_counter[key[1]] += 1
                name = f"Unnamed {key[1]} #{unnamed_counter[key[1]]}"
                rid = f"osm:{osm_ids[0]}" if len(members) == 1 else f"osm:merged/{_slug(name)}"
            runs.append(Run(rid, name, diff, groom, xy, None, osm_ids))

    # Attach / create from area trails
    by_name = defaultdict(list)
    for r in runs:
        by_name[re.sub(r" \(\d+\)$", "", r.name).lower()].append(r)
    for a in parsed.areas:
        poly = _largest_polygon(a.polygon)
        ring = np.asarray(poly.exterior.coords)
        if a.props.name and a.props.name.lower() in by_name:
            # Attach to the same-name chain closest to the polygon (overlap = distance 0).
            r = min(by_name[a.props.name.lower()],
                    key=lambda r: LineString(r.centerline).distance(poly) if len(r.centerline) > 1
                    else float("inf"))
            if r.polygon is None or Polygon(r.polygon).area < poly.area:
                r.polygon = ring
            r.osm_ids.append(a.osm_id)
        elif a.props.name and elev is not None:
            z = np.asarray(elev(ring[:, 0], ring[:, 1]), float)
            top, bot = ring[int(np.nanargmax(z))], ring[int(np.nanargmin(z))]
            runs.append(Run(f"osm:area/{a.osm_id}", a.props.name, a.props.difficulty,
                            a.props.grooming, np.vstack([top, bot]), ring, [a.osm_id]))

    # Ensure unique ids
    seen: Counter = Counter()
    for r in runs:
        seen[r.id] += 1
        if seen[r.id] > 1:
            r.id = f"{r.id}-{seen[r.id]}"
    return runs


# --------------------------------------------------------------------------- #
# Run statistics
# --------------------------------------------------------------------------- #


def run_stats(run: Run, elev: Elev, step: float = 5.0, window: float = 30.0) -> dict:
    """Compute the length, vertical drop and slope of a run.

    Args:
        run: Run to measure.
        elev: Elevation function elev(x, y).
        step: Sample spacing in meters.
        window: Distance in meters over which the maximum slope is averaged.

    Returns:
        Dict with `length_m` (horizontal), `vertical_m`, `top_z`, `bottom_z`, `mean_slope_deg` and
        `max_slope_deg`.
    """
    pts, s = resample_polyline(run.centerline, step)
    z = np.asarray(elev(pts[:, 0], pts[:, 1]), float)
    length = float(s[-1])
    drop = float(z[0] - z[-1])
    mean_slope = float(np.degrees(np.arctan2(drop, length))) if length > 0 else 0.0
    k = max(1, int(round(window / step)))
    if len(z) > k:
        dz = z[:-k] - z[k:]
        ds = s[k:] - s[:-k]
        max_slope = float(np.degrees(np.arctan2(np.max(np.abs(dz)), ds[np.argmax(np.abs(dz))])))
    else:
        max_slope = mean_slope
    return {
        "length_m": length,
        "vertical_m": drop,
        "top_z": float(z[0]),
        "bottom_z": float(z[-1]),
        "mean_slope_deg": mean_slope,
        "max_slope_deg": max_slope,
    }
