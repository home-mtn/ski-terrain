# ski-terrain

Real ski terrain from open data. Give it a bounding box in the United States, and it gives
you the ground, the trails, the lifts and the woods.

- **Elevation** from the U.S. Geological Survey's 3D Elevation Program (3DEP): bare earth,
  laser-scanned at 1 m in much of the country.
- **Trails, lifts and woods** from [OpenStreetMap](https://www.openstreetmap.org/copyright),
  if you want them.
- **A smooth surface** you can ask for height, slope and curvature at any point.
- **An export** in a few small text files that any language can read.

## Install

You need [uv](https://docs.astral.sh/uv/), which gets the right Python by itself.

```sh
git clone https://github.com/home-mtn/ski-terrain
cd ski-terrain
uv sync
```

## Use

There's a made-up hill called `demo` to try things on. It needs no network:

```sh
uv run ski-terrain info demo
uv run ski-terrain map demo
```

For a real place, give a name of your own and a box: west, south, east, north, in degrees.

```sh
uv run ski-terrain fetch my-hill --bbox W S E N
uv run ski-terrain runs my-hill
uv run ski-terrain map my-hill
uv run ski-terrain export my-hill
```

| Command | What it does |
|---|---|
| `fetch NAME --bbox W S E N` | Downloads a box into `cache/NAME/` |
| `info NAME` | Size, elevation, slope and surface |
| `runs NAME` | The runs, with length, vertical and steepness, and the lifts |
| `map NAME` | Draws a shaded map, `out/NAME.png` |
| `export NAME` | Writes text files for another program, `out/NAME/` |

Useful with `fetch`:

- `--dry-run` says how big the grid would be, and fetches nothing.
- `--no-osm` leaves OpenStreetMap out, so you get public-domain elevation and nothing else.
- `--res 3` sets the distance between points in meters. Without it, that's 2 m, or more for a
  big box. The most is 8 million points.

Every command takes `--json`. Results go to stdout, progress goes to stderr, and nothing asks
a question. AI agents can start with [AGENTS.md](AGENTS.md).

In Python:

```python
from ski_terrain.data import BBox, fetch, load_runs
from ski_terrain.terrain import Heightfield

fetch("my-hill", BBox(west, south, east, north))
hill = Heightfield.load("cache/my-hill")
height, dx, dy, dxx, dxy, dyy = hill.sample(1200.0, 800.0)  # local meters
```

[The files](docs/format.md) describes everything it writes.

## Whose data it is

The code is under the [MIT license](LICENSE). The data isn't ours, and there's none in this
repository. What you fetch has its own terms:

| Data | Files | Terms |
|---|---|---|
| Elevation, U.S. Geological Survey | `terrain.npz`, `coef.b64.txt` | Public domain |
| Trails, lifts and woods, © OpenStreetMap contributors | `runs.json`, `surface.npz`, `surface.b64.txt` | [Open Database License (ODbL) 1.0](https://opendatacommons.org/licenses/odbl/1-0/) |

If you publish something made with the OpenStreetMap files:

- **Give credit** where people will see it: "© OpenStreetMap contributors", with a link to
  <https://www.openstreetmap.org/copyright>.
- **Share alike.** A database you make from them stays under the ODbL, and you have to offer
  it to the people you give it to.

To make that easy, OpenStreetMap's data is never mixed into the elevation files. Each folder
has a `NOTICE.txt` that says which file is whose, `meta.json` and `terrain.json` say the same
for programs, and maps have the credit on them. Keep those when you pass the files on. This
is a summary and not legal advice: the license is what counts.

`fetch` gets OpenStreetMap's data from the [Overpass API](https://wiki.openstreetmap.org/wiki/Overpass_API),
which volunteers run for everyone. It asks once for each box and keeps the answer, says who it
is, and waits when it's told to. Please don't use it to go through the country box by box. For
that, [run a server of your own](https://wiki.openstreetmap.org/wiki/Overpass_API/Installation)
and set `SKI_TERRAIN_OVERPASS_URL`.

This project isn't connected to OpenStreetMap or the U.S. Geological Survey, and neither
endorses it.

## Settings

| Variable | What it does |
|---|---|
| `SKI_TERRAIN_CACHE_DIR` | Where fetched areas are kept, instead of `cache/` |
| `SKI_TERRAIN_OVERPASS_URL` | Another Overpass server |
| `SKI_TERRAIN_CONTACT` | How to reach you, such as an address. It's sent to the Overpass server with each query, so its operators can write to you if something's wrong |

## Tests

```sh
uv run pytest
```

They need no network.
