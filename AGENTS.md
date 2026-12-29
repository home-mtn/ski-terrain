# For AI agents

`ski-terrain` turns a bounding box in the United States into terrain files. It never prompts. Add `--json`
to any command to get one JSON document on stdout. Progress and errors go to stderr, and the exit code is 0
only on success.

## Getting terrain

1. Work out a box in WGS 84 degrees, in GeoJSON order: **west, south, east, north**. In the United States,
   west and east are almost always negative. Both `--bbox W S E N` and `--bbox W,S,E,N` work. A ski area is
   usually 2 to 8 km across.
2. Validate it without using the network:
   `uv run ski-terrain fetch NAME --bbox W S E N --dry-run --json`
3. Fetch it by running the same command without `--dry-run`. This can take a few minutes. Add `--osm` only if
   you need trails, lifts or woods.
4. Read the result with `info NAME --json`, `runs NAME --json` (needs `--osm` data), `map NAME` or
   `export NAME --json`.

`NAME` is a folder name made of letters, digits, `-`, `_` and `.`. Reusing a name replaces that area.

To try the commands offline, run `uv run tests/synthetic_hill.py`. It creates a synthetic area called `demo`.

## Rules

- **Only fetch what you need.** The Overpass API behind `--osm` is a shared service run by volunteers. Don't
  loop over many boxes, run fetches in parallel, or use `--refresh` unless the user wants newer data.
  Responses are saved, so repeating a command doesn't download anything.
- **Don't retry failed fetches in a loop.** The tool has already waited and retried. Tell the user, or fetch
  again without `--osm` if elevation is enough. Overpass may drop connections from cloud machines. If that
  happens, the user has to run the fetch on their own computer. Don't switch to another server to get around
  it.
- **Keep the credits.** Anything made from `runs.json`, `surface.npz` or `surface.b64.txt` must credit
  OpenStreetMap and follow the ODbL. Keep `NOTICE.txt` with the files, and point the user to
  [DataUsage.md](DataUsage.md) if they plan to publish. The `attribution` and `sources` fields in the JSON
  say what applies.
- **Don't commit fetched data** to this repository.

## Working on the code

Run the tests with `uv run pytest`. They don't use the network, and new tests shouldn't either. Use made-up
places in tests. Units are meters, x is east, y is north, and row 0 of every grid is the southernmost. Keep
OpenStreetMap data and elevation in separate files. Use American spelling, and say "trail" instead of
"piste" except in OpenStreetMap tags.

After changing `demo/whiteface.ipynb`, run it again so the saved output matches. It downloads elevation for
Whiteface Mountain:
`uv run --with nbconvert --with ipykernel jupyter nbconvert --to notebook --execute --inplace demo/whiteface.ipynb`

Three skills in [.claude/skills](.claude/skills/README.md) cover the writing: `humanizer` for documents and
docstrings, `better-microcopy` for command output, and `python-docstrings` for docstring structure. Two
exceptions to `python-docstrings`:

- Leave types out of `Args` and `Returns`, because the signature has them. Give units, array shapes and the
  meaning of None.
- One line is enough for `cmd_` functions and for methods that `TerrainSurface` already describes.

Don't run `humanizer` on the "For AI agents" section of the README. Its style is deliberate.

If a module uses acronyms or jargon, define them in a `Definitions:` block at the end of its docstring: one
plain dictionary definition each, only for terms that file uses. Skip common programming terms.

Examples in docstrings run as tests.
