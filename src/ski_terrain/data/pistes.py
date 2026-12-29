"""Parse Overpass JSON into pistes, merge fragmented runs, orient them, parse lifts.

Pipeline:
    parse_osm(data, to_xy)      -> pieces (line pistes), areas (polygon pistes), lifts
    build_runs(parsed, elev)     -> list[interfaces.Run], merged + oriented top->bottom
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
class PisteProps:
    """What a piste's tags say about it.

    Attributes:
        name: piste:name, or else name. None if it has neither.
        difficulty: piste:difficulty in lower case, or "unknown".
        grooming: piste:grooming as tagged, or None.
        gladed: Whether gladed or piste:gladed is "yes".
        width: The number that piste:width or width starts with, taken as meters, or None.
    """

    name: str | None
    difficulty: str
    grooming: str | None
    gladed: bool
    width: float | None

    @property
    def surface(self) -> SurfaceType:
        """The snow these tags suggest. See `surface_for`."""
        return surface_for(self.grooming, self.gladed, self.difficulty)


@dataclass
class Piece:
    """One way that's mapped as a line and tagged as a downhill piste.

    Attributes:
        osm_id: The way, such as "way/123".
        props: What its tags say.
        xy: (N, 2) points in meters, in the order they're mapped.
    """

    osm_id: str
    props: PisteProps
    xy: np.ndarray

    @property
    def length(self) -> float:
        """Length on the map, in meters."""
        return polyline_length(self.xy)


@dataclass
class AreaPiste:
    """A downhill piste that's mapped as an area.

    Attributes:
        osm_id: The way or relation, such as "relation/123".
        props: What its tags say.
        polygon: Its outline, in meters.
    """

    osm_id: str
    props: PisteProps
    polygon: Polygon | MultiPolygon


@dataclass
class Lift:
    """A way with an aerialway tag.

    Attributes:
        id: Stable id, such as "osm:way/123".
        name: The lift's name, or None.
        type: The value of the aerialway tag, such as "chair_lift".
        line: (N, 2) points in meters, in the order they're mapped.
    """

    id: str
    name: str | None
    type: str
    line: np.ndarray


@dataclass
class ParsedOSM:
    """What was found in an Overpass answer, all in the same coordinates.

    Attributes:
        pieces: Pistes mapped as lines.
        areas: Pistes mapped as areas.
        lifts: Lifts.
        forests: Polygons of woods. A wood can be far bigger than the box, and only the raster clips it.
    """

    pieces: list[Piece] = field(default_factory=list)
    areas: list[AreaPiste] = field(default_factory=list)
    lifts: list[Lift] = field(default_factory=list)
    forests: list = field(default_factory=list)

    def shifted(self, dx: float, dy: float) -> "ParsedOSM":
        """Move everything.

        Args:
            dx: Meters to move it east.
            dy: Meters to move it north.

        Returns:
            A moved copy.
        """
        from shapely.affinity import translate

        off = np.array([dx, dy])
        return ParsedOSM(
            pieces=[Piece(p.osm_id, p.props, p.xy + off) for p in self.pieces],
            areas=[AreaPiste(a.osm_id, a.props, translate(a.polygon, dx, dy)) for a in self.areas],
            lifts=[Lift(lf.id, lf.name, lf.type, lf.line + off) for lf in self.lifts],
            forests=[translate(f, dx, dy) for f in self.forests],
        )

    def clipped(self, bounds: Polygon) -> "ParsedOSM":
        """Keep only the parts of the pistes that are inside an area.

        OpenStreetMap returns a trail whole if any of it is in the box, and there's no ground to put the
        rest on. A line that's cut in two becomes two pieces. A lift that crosses the edge keeps its real
        ends, and woods aren't clipped.

        Args:
            bounds: The area to keep.

        Returns:
            A clipped copy.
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
                areas.append(AreaPiste(a.osm_id, a.props, polys[0] if len(polys) == 1 else MultiPolygon(polys)))
        lifts = [lf for lf in self.lifts if LineString(lf.line).intersects(bounds)]
        return ParsedOSM(pieces, areas, lifts, self.forests)


def surface_for(grooming: str | None, gladed: bool, difficulty: str) -> SurfaceType:
    """Work out whether a piste is groomed from its tags.

    Glades are ungroomed. After that the grooming tag decides. Without one, freeride and extreme
    pistes are ungroomed and the rest are groomed.

    Args:
        grooming: The value of piste:grooming, which can be a list with semicolons, or None.
        gladed: Whether it's a glade.
        difficulty: The value of piste:difficulty.

    Returns:
        GROOMED or UNGROOMED.

    Example:
        >>> surface_for("classic;mogul", False, "expert").name
        'UNGROOMED'
        >>> surface_for(None, False, "easy").name
        'GROOMED'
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


def _props(tags: dict, fallback: dict | None = None) -> PisteProps:
    fb = fallback or {}

    def get(k):
        return tags.get(k) if tags.get(k) is not None else fb.get(k)

    name = get("piste:name") or get("name")
    diff = (get("piste:difficulty") or "unknown").strip().lower()
    gladed = (get("gladed") or "").lower() == "yes" or (get("piste:gladed") or "").lower() == "yes"
    return PisteProps(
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
    """Assemble multipolygon member ways (possibly split) into polygons."""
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
    """Find the woods in an Overpass answer: natural=wood and landuse=forest.

    Args:
        data: Overpass's JSON, from a query that ends in `out tags geom`.
        to_xy: Projects arrays of longitude and latitude to x and y, in meters.

    Returns:
        Shapely polygons. Woods that are also tagged as pistes are left out.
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
    """Find the downhill pistes and lifts in an Overpass answer. For woods, see `parse_forests`.

    Ways take the name and other tags of a piste relation they belong to, where they have none of
    their own.

    Args:
        data: Overpass's JSON, from a query that ends in `out tags geom`.
        to_xy: Projects arrays of longitude and latitude to x and y, in meters.

    Returns:
        The pistes and lifts, in the coordinates `to_xy` gives. `forests` is empty.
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
                out.areas.append(AreaPiste(f"relation/{el['id']}", _props(tags), poly))
            continue
        # route / piste / site relation: pass tags to members
        for m in el.get("members", []):
            if m.get("type") != "way":
                continue
            inherited.setdefault(m["ref"], {}).update({k: v for k, v in tags.items() if k != "type"})
            if m["ref"] not in ways and m.get("geometry"):
                # member way not returned on its own (not tagged as piste): synthesize it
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
            out.areas.append(AreaPiste(f"way/{wid}", props, poly))
        else:
            out.pieces.append(Piece(f"way/{wid}", props, xy))
    return out


# --------------------------------------------------------------------------- #
# Geometry helpers
# --------------------------------------------------------------------------- #


def polyline_length(xy: np.ndarray) -> float:
    """Length of a line.

    Args:
        xy: (N, 2) points.

    Returns:
        Its length, in the units of `xy`. 0 for fewer than two points.
    """
    return float(np.sum(np.hypot(*np.diff(xy, axis=0).T))) if len(xy) > 1 else 0.0


def resample_polyline(xy: np.ndarray, step: float) -> tuple[np.ndarray, np.ndarray]:
    """Put points at even distances along a line.

    Args:
        xy: (N, 2) points, in meters.
        step: Meters between the new points. The last gap can be shorter.

    Returns:
        (points, distances): the (M, 2) new points, and how far along the line each one is. A line of
        length 0 gives one point.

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
    """Join pieces that meet end to end.

    Each chain starts from the longest piece that's left, and takes the longest one that fits at
    either end until none does. A branch that's left over becomes a chain of its own.

    Args:
        pieces: The pieces.
        tol: About how close two ends have to be to meet, in meters.

    Returns:
        The chains. Each is a list of (piece, reversed) in order, where `reversed` says that the
        piece runs the other way.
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
    """Turn a chain into one line.

    Args:
        chain: A chain from `chain_pieces`.

    Returns:
        (N, 2) points. Where two pieces meet, the point is there once.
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
    """Turn a line around if it ends higher than it starts.

    Args:
        xy: (N, 2) points.
        elev: Gives the elevation at x and y. None leaves the line as it is.

    Returns:
        The line, with its higher end first.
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
    """Join the pieces of each run, and make Runs of them.

    - Pieces with the same name, in any case, are joined end to end. If that leaves more than one
      chain, the longest keeps the name and the rest become "Name (2)", "Name (3)" and so on.
    - Pieces without a name are joined to others of the same difficulty, as "Unnamed <difficulty> #k".
    - An area with a name gives its outline to the nearest run of that name, and a run that's given
      more than one keeps the biggest. If there's no such run, the area becomes one, with a straight line from its highest to its lowest corner and an id that starts
      with "osm:area/". That needs `elev`.
    - An area without a name is left out.

    Args:
        parsed: The pistes, in local meters.
        elev: Gives the elevation at x and y. None leaves lines in the order they're mapped.
        tol: About how close two ends have to be to meet, in meters.

    Returns:
        The runs. No two have the same id.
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

    # Attach / create from area pistes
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
    """Measure a run.

    Args:
        run: The run.
        elev: Gives the elevation at x and y.
        step: Meters between the points that are measured.
        window: Length the steepest part is averaged over, in meters.

    Returns:
        A dict of `length_m`, which is the length on the map, `vertical_m`, `top_z`, `bottom_z`,
        `mean_slope_deg` and `max_slope_deg`.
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
