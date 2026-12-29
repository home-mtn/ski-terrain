# Data usage

The code in this repository is under the [MIT license](LICENSE). The data you download with it isn't
ours, and it comes with its own terms.

This page summarizes how we read those terms. It isn't legal advice. If you're publishing or selling
something built on this data, read the licenses themselves.

| Source | Files | License |
|---|---|---|
| Elevation from the U.S. Geological Survey (USGS) 3D Elevation Program (3DEP) | `terrain.npz`, `coef.b64.txt` | Public domain |
| OpenStreetMap trails, lifts and woods (only with `--osm`) | `runs.json`, `surface.npz`, `surface.b64.txt` | [Open Database License (ODbL) 1.0](https://opendatacommons.org/licenses/odbl/1-0/) |

The two sources are never mixed in one file, so elevation stays in the public domain even when you also
download OpenStreetMap data. If you didn't use `--osm`, only the first row applies, and
`surface.b64.txt` just marks cells with no elevation.

Every folder this tool writes has a `NOTICE.txt` with the terms for its files. `meta.json` and
`terrain.json` have the same information under `sources`.

## USGS elevation

You can use it for anything. USGS asks for a credit, such as "Elevation: U.S. Geological Survey 3DEP".

## OpenStreetMap data

The ODbL allows any use, including commercial use, with conditions. They only
apply when you share your work publicly. Using the data privately or inside your organization doesn't
trigger them (section 4.5c).

### If you publish a map, image, video or game

Credit OpenStreetMap where people will see it, and say that the data is available under the ODbL
(section 4.3). This wording works:

> Contains information from [OpenStreetMap](https://www.openstreetmap.org/copyright), which is made
> available under the [Open Database License (ODbL)](https://opendatacommons.org/licenses/odbl/1-0/).

If you can't use links, write out the URLs. Maps drawn with `ski-terrain map` already have a credit in
the corner, so don't crop it out.

You also have to offer people the database behind your work (section 4.6). `runs.json` and `surface.npz`
count as modified databases, because this tool clips and merges the original data. You can either:

- share the files themselves, for free if it's a download, or
- share the method that produced them. For unmodified output, that's a link to this repository plus the
  bounding box and options you used.

### If you share the files, or data made from them

- License them under the ODbL. This includes any database you build from them, such as an edited
  `runs.json` (section 4.4).
- Include `NOTICE.txt` and keep the license fields inside the files (section 4.2).
- Don't add copy protection (DRM) or terms that restrict what people can do with the data, unless you also provide an
  unrestricted copy that's just as easy to get (section 4.7).

Your own code, art and other data don't have to be under the ODbL just because they ship alongside these
files (section 4.5a).

## The Overpass API

`--osm` downloads from the [Overpass API](https://wiki.openstreetmap.org/wiki/Overpass_API), a free
service run by volunteers. This tool sends one query per area, saves the response, and waits when the
server is busy.

Please don't use the public server to download whole regions box by box. For that,
[run your own Overpass server](https://wiki.openstreetmap.org/wiki/Overpass_API/Installation) and set
`SKI_TERRAIN_OVERPASS_URL`.

## Affiliation

This project isn't affiliated with or endorsed by OpenStreetMap or the U.S. Geological Survey.
