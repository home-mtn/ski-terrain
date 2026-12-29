# File formats

## Definitions

- **Coordinate Reference System (CRS)**: A system that ties coordinates to locations on Earth.
- **Universal Transverse Mercator (UTM)**: A set of map projections that splits the world into 60 zones and measures positions in meters.
- **Not a Number (NaN)**: A floating-point value that stands for a missing or undefined number.
- **B-spline**: A smooth curve or surface built from polynomial pieces. Its shape is set by numbers called coefficients.
- **Gaussian smoothing**: Averaging each value with its neighbors, where closer neighbors count more. Sigma sets how far the averaging reaches.
- **Base64**: A way to write binary data as plain text.

## Coordinates

Coordinates are in meters: x is east, y is north and z is up. They're local, meaning the UTM
coordinates minus `origin_e` and `origin_n`.

**Row 0 of every grid is the southernmost row.** Most images and GeoTIFFs start with the northernmost, so
flip them before comparing.

For the license of each file, see [DataUsage.md](../DataUsage.md).

## Fetched areas: `cache/<name>/`

### `terrain.npz`

Bare-earth elevation from USGS.

| Key | Type | Description |
|---|---|---|
| `z` | float32, `(ny, nx)` | Elevation. NaN marks missing data |
| `x0`, `y0` | float64 | Center of cell `[0, 0]` |
| `dx`, `dy` | float64 | Grid spacing |
| `crs` | string | Projected CRS, such as `EPSG:32615` |
| `origin_e`, `origin_n` | float64 | Local origin, in `crs` |

`z[j, i]` is the elevation at `x = x0 + i*dx`, `y = y0 + j*dy`.

### `surface.npz` (with `--osm`)

Snow surface from OpenStreetMap, on the same grid.

| Key | Type | Description |
|---|---|---|
| `surface` | uint8, `(ny, nx)` | 0 off trail, 1 groomed trail, 2 ungroomed trail, 3 trees |
| `attribution`, `license`, `license_url` | string | Terms for this file |

Trails mapped as a line are drawn at their tagged width, or at a typical width for their difficulty.

### `runs.json` (with `--osm`)

Ski runs and lifts from OpenStreetMap. Each run has:

| Key | Description |
|---|---|
| `id`, `name` | Stable id, and the name of the run |
| `difficulty`, `grooming` | Values of the `piste:difficulty` and `piste:grooming` tags |
| `centerline` | `[x, y]` points from top to bottom |
| `polygon` | Outline, or null if the run isn't mapped as an area |
| `osm_ids` | OpenStreetMap elements that make up the run |

Connected pieces with the same name are merged into one run. Runs are clipped to the grid. Lifts that
reach into the grid are kept whole.

### Other files

- `meta.json` has the bounding box, grid, download date, age of the OpenStreetMap data, and `sources`,
  which lists the files and license for each data source. `runs` and `lifts` are counts, or null without
  `--osm`.
- `NOTICE.txt` has the license terms.
- `raw/` has the original downloads, so fetching the same area again doesn't download anything.

## Exported areas: `out/<name>/`

Exports leave out the area's name and location.

| File | Description |
|---|---|
| `terrain.json` | Grid, decoding parameters and credits |
| `coef.b64.txt` | Spline coefficients of the ground |
| `surface.b64.txt` | Surface codes from `surface.npz`, plus 255 for cells with no elevation |
| `NOTICE.txt` | License terms. Include it when you share the other files |

### Decoding `surface.b64.txt`

Decode the base64, then gunzip it. The result is uint8, `(ny, nx)`, in row-major order.

### Decoding `coef.b64.txt`

You need the `coef` object from `terrain.json`.

1. Decode the base64, then gunzip it. The result is `rows` x `cols` little-endian int16 values.
2. Replace the first value with `r00`.
3. Take the cumulative sum along each row, then along each column. Use at least 32-bit integers.
4. Multiply by `scale` and add `z0`.

The result is the coefficients of an interpolating uniform cubic B-spline, with `pad` extra rows and
columns on every side. Height, slope and curvature are continuous, and evaluating a point only takes the
16 coefficients around it. The terrain was smoothed with a Gaussian of `snow_sigma_m` before fitting, to
imitate snow cover.

For working code, see `load_export` in `src/ski_terrain/export.py` and `Heightfield.sample` in
`src/ski_terrain/terrain.py`.
