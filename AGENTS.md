# For AI agents

`ski-terrain` turns a bounding box in the United States into terrain files. Nothing is
interactive. Add `--json` to any command for one JSON document on stdout. Progress and errors
go to stderr, and the exit code is 0 only if it worked.

## Getting terrain

1. Work out a box in WGS 84 degrees, in GeoJSON's order: **west, south, east, north**. In the
   United States west and east are negative. Both `--bbox W S E N` and `--bbox W,S,E,N` work.
   A ski area is usually 2 to 8 km across.
2. Check it without using the network:
   `uv run ski-terrain fetch NAME --bbox W S E N --dry-run --json`
3. Fetch it: the same command without `--dry-run`. It can take a few minutes.
4. Read it: `info NAME --json`, `runs NAME --json`, `map NAME`, `export NAME --json`.

`NAME` is a folder name you choose: letters, digits, `-`, `_` and `.`. Using one again replaces
what was fetched under it. To try the commands
without a network, use the made-up area `demo`.

## Rules

- **Fetch only what's needed.** The Overpass API is a shared, volunteer-run service. Don't
  loop over many boxes, don't run fetches in parallel, and don't use `--refresh` unless the
  user wants newer data. Answers are cached, so running a command again is free.
- **If a fetch fails, don't retry in a loop.** It has already waited and tried again. Tell the
  user, or use `--no-osm` if elevation alone is enough.
  Overpass may drop connections from cloud machines. Then the fetch has to run on the user's own
  computer: don't look for another server to get around it.
- **Keep the credits.** Anything made from `runs.json`, `surface.npz` or `surface.b64.txt` has
  to credit "© OpenStreetMap contributors" with a link to
  <https://www.openstreetmap.org/copyright>, and databases made from them stay under the ODbL.
  The `attribution` and `sources` fields in the JSON say what applies. Keep `NOTICE.txt` with
  the files, and tell the user about these terms if they're going to publish.
- **Don't commit fetched data** to this repository.

## Working on the code

`uv run pytest` runs the tests. They need no network, and new ones shouldn't either. Use made-up
places in them. Units are meters, x is east, y is north, and row 0 of every grid is the southernmost.
OpenStreetMap's data and the elevation always go in separate files.

Three skills in [.claude/skills](.claude/skills/README.md) cover the writing: `humanizer` for
documents, `better-microcopy` for what the commands print, and `python-docstrings` for docstrings.
Two exceptions to the last one:

- Leave types out of `Args` and `Returns`. The signature has them. Say the unit, the shape of an
  array and what None means.
- One line is enough for a `cmd_` function, and for a method that's described in `TerrainSurface`.

The examples in docstrings run with the tests.
