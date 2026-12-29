# ski-terrain

`ski-terrain` is a command-line tool that turns a bounding box into ski terrain you can use in a game,
simulation or map. It covers the United States and needs an internet connection to download data.

![Trail map of Whiteface Mountain with 102 runs and 11 lifts, drawn over shaded relief](https://raw.githubusercontent.com/home-mtn/ski-terrain/main/docs/images/whiteface.jpg)

This is Whiteface Mountain in New York, made with two commands:

```sh
uvx ski-terrain fetch whiteface --bbox -73.915 44.35 -73.856 44.375 --res 3 --osm
uvx ski-terrain map whiteface
```

Trails and lifts © [OpenStreetMap](https://www.openstreetmap.org/copyright) contributors, available under the
[Open Database License](https://opendatacommons.org/licenses/odbl/1-0/).

## Why not build your own pipeline?

You could, since the data is free. The work is in everything between the download and terrain you can ski
on, and this repository has already done it:

- Elevation tiles are downloaded, reprojected and resampled onto one grid in meters. If the server
  can't provide one resolution, the tool tries others.
- The surface is a spline, so slope and curvature are continuous. Physics on a raw elevation grid jitters
  at every cell edge.
- OpenStreetMap splits a single run into many pieces, often drawn uphill. They're merged into whole runs
  that go from top to bottom, with length, vertical drop and steepness.
- Exports are a few small text files with a [documented format](https://github.com/home-mtn/ski-terrain/blob/main/docs/format.md), so you can load them from
  any language.
- Public-domain elevation stays separate from OpenStreetMap data, and every output includes the credits it
  needs.

Elevation comes from the U.S. Geological Survey (USGS) through its
[3D Elevation Program](https://www.usgs.gov/3d-elevation-program). Additional layers are provided by [OpenStreetMap](https://www.openstreetmap.org/copyright).

## Install

Requires Python 3.12 or later. To run the command without installing anything, use
[uv](https://docs.astral.sh/uv/):

```sh
uvx ski-terrain --help
```

To install the command and the Python library:

```sh
pip install ski-terrain
```

This is an early release, so the Python library may change between versions.

## Demo

[demo/whiteface.ipynb](https://github.com/home-mtn/ski-terrain/blob/main/demo/whiteface.ipynb) draws the map above and measures how steep the mountain and its
runs are. You can read it on GitHub without installing anything. To run it yourself:

```sh
git clone https://github.com/home-mtn/ski-terrain
cd ski-terrain
uv run --with jupyterlab jupyter lab demo/whiteface.ipynb
```

## Command line

Fetch an area by giving it a name and a bounding box in degrees, in the order west, south, east, north.
Add `--osm` to include trails, lifts and woods.

```sh
ski-terrain fetch my-hill --bbox W S E N --osm
ski-terrain runs my-hill
ski-terrain export my-hill
```

| Command | Description |
|---|---|
| `fetch NAME --bbox W S E N` | Download an area to `cache/NAME/`. Replaces any area with the same name |
| `info NAME` | Show the size, elevation range, slope and surface |
| `runs NAME` | List runs with their length, vertical drop and steepness, and count the lifts. Requires `--osm` data |
| `map NAME` | Draw a trail map to `out/NAME.png`. Without `--osm` data it only shows the terrain |
| `export NAME` | Write text files for use in other programs to `out/NAME/` |

### Fetch options

- `--osm` also downloads trails, lifts and woods from OpenStreetMap. This data has
  [license conditions](https://github.com/home-mtn/ski-terrain/blob/main/DataUsage.md) if you publish it, so it's off by default.
- `--res METERS` sets the grid spacing, which is how far apart the elevation points are. At `--res 2` a
  3 x 3 km area has 2.25 million points, enough to show cat tracks where USGS has laser scans (lidar). At `--res 8` it has about
  140,000, which is enough for an overview and much faster to download. The default is 2, or the finest
  spacing that keeps a large area under 8 million points. The minimum is 1.
- `--dry-run` shows the grid size without downloading anything.
- `--refresh` downloads everything again instead of using saved copies.

### Environment variables

| Variable | Description |
|---|---|
| `SKI_TERRAIN_CACHE_DIR` | Where to store fetched areas. Defaults to `cache/` |
| `SKI_TERRAIN_OVERPASS_URL` | Server to use for OpenStreetMap data. Must run the Overpass API |
| `SKI_TERRAIN_CONTACT` | Email or URL to include in Overpass requests, so the server's operators can reach you |

## Python library

You can also use the package directly. `Heightfield` returns the height, slope and curvature at any point,
including between grid points:

```python
from ski_terrain.data import BBox, fetch, load_runs
from ski_terrain.terrain import Heightfield

fetch("my-hill", BBox(west, south, east, north), use_osm=True)

hill = Heightfield.load("cache/my-hill")
h, dx, dy, dxx, dxy, dyy = hill.sample(1200.0, 800.0)  # meters from the southwest corner

runs = load_runs("cache/my-hill")
```

## For AI agents

**You can drive this tool end to end without human input.** Every command is non-interactive, idempotent,
and machine-readable.

- **Start here:** read [AGENTS.md](https://github.com/home-mtn/ski-terrain/blob/main/AGENTS.md). It is the source of truth for agent usage and contains hard
  rules on rate limits and attribution.
- **Structured output:** pass `--json` to any command. You get exactly one JSON document on stdout; progress
  and errors go to stderr.
- **Success criterion:** exit code `0`. Anything else is a failure — read stderr, surface it to the user, and
  do **not** retry in a loop.
- **Bounding box order:** `west south east north` (GeoJSON). Not `lat, lon`. In the US, west and east are
  almost always negative.
- **Verify before you fetch:** run with `--dry-run --json` first. It validates the box, uses no network, and
  returns the grid size.
- **OpenStreetMap is opt-in:** only pass `--osm` when the task needs trails, lifts, or woods. If you do,
  preserve `NOTICE.txt` and tell the user about [DataUsage.md](https://github.com/home-mtn/ski-terrain/blob/main/DataUsage.md).

```sh
uvx ski-terrain fetch NAME --bbox W S E N --dry-run --json   # 1. validate
uvx ski-terrain fetch NAME --bbox W S E N --json             # 2. fetch
uvx ski-terrain info NAME --json                             # 3. inspect
uvx ski-terrain export NAME --json                           # 4. export
```

## Data and license

The code is under the [MIT license](https://github.com/home-mtn/ski-terrain/blob/main/LICENSE). The data you download has its own terms: USGS elevation is in
the public domain, and OpenStreetMap data is under the Open Database License (ODbL). Read
[DataUsage.md](https://github.com/home-mtn/ski-terrain/blob/main/DataUsage.md) before you publish anything made with it.

## Contributing

See [CONTRIBUTING.md](https://github.com/home-mtn/ski-terrain/blob/main/CONTRIBUTING.md).
