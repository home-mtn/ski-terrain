# The files

x is east, y is north and z is up, in meters. Positions are local: subtract `origin_e` and
`origin_n` from the UTM coordinates. **Row 0 of every grid is the southernmost.** Pictures and
most map files start with the northernmost.

## What `fetch` writes, in `cache/<name>/`

**`terrain.npz`**: the elevation. Public domain.

| Key | Type | What it is |
|---|---|---|
| `z` | float32, `(ny, nx)` | Height of the bare ground. NaN where there's no data |
| `x0`, `y0` | float64 | Where the center of cell `[0, 0]` is |
| `dx`, `dy` | float64 | Cell size |
| `crs` | text | The map projection, such as `EPSG:32615` |
| `origin_e`, `origin_n` | float64 | Where local `(0, 0)` is in that projection |

`z[j, i]` is the height at `x = x0 + i*dx`, `y = y0 + j*dy`.

**`surface.npz`**: what OpenStreetMap has on the ground. ODbL. Not there with `--no-osm`.
`surface` is uint8, `(ny, nx)`, on the same grid: 0 open, 1 groomed run, 2 ungroomed run, 3
trees. The file has its `attribution` and `license` in it too. A run mapped as a line gets its
width from OpenStreetMap, or a typical one for its difficulty.

**`runs.json`**: the runs and lifts. ODbL. Not there with `--no-osm`. A run has an id, a name,
a difficulty, how it's groomed, a center line from top to bottom, an outline if it was mapped
as an area, and the OpenStreetMap elements it came from. Pieces with the same name that share
an end are joined. Runs are cut at the edge of the grid, and lifts aren't.

**`meta.json`**: the box, the grid, when it was fetched, how old OpenStreetMap's data was, and
in `sources`, which files are whose. `runs` and `lifts` are how many there are, or null with
`--no-osm`. **`NOTICE.txt`** says the last part for people.
**`raw/`** keeps the downloads, so a second run doesn't fetch them again.

## What `export` writes, in `out/<name>/`

These have local coordinates only: nothing in them says where the place is.

| File | What's in it | Terms |
|---|---|---|
| `terrain.json` | The grid, how to read the other two, and the credits | |
| `coef.b64.txt` | The ground, as the coefficients of a smooth surface | Public domain |
| `surface.b64.txt` | The surface codes above, and 255 where there's no elevation | ODbL, unless fetched with `--no-osm` |
| `NOTICE.txt` | Whose data it is. Keep it with the others | |

**The surface codes** are uint8, `(ny, nx)`, row by row, compressed with gzip and written as
base64.

**The ground** is an interpolating uniform cubic B-spline. It passes through every point of
the grid, which has been smoothed a little (`snow_sigma_m`) the way snow would. Its slope and
curvature have no jumps, and any point needs only the 16 coefficients around it. There are
`pad` extra rows and columns of coefficients on each side of the grid.

To read `coef.b64.txt`, with `coef` from `terrain.json`:

1. Decode the base64 and then the gzip. You have `rows` x `cols` little-endian int16 numbers.
2. Replace the first one with `r00`.
3. Add them up along each row, and then along each column: `q[j, i]` is the sum of all the
   numbers at or before row `j` and column `i`. Use 32-bit integers or bigger.
4. The coefficient is `q * scale + z0`.

`load_export` in `src/ski_terrain/export.py` does this, and `Heightfield.sample` in
`src/ski_terrain/terrain.py` shows how to get the height, slope and curvature from them.
