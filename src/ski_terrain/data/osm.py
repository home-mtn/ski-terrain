"""OpenStreetMap: the pistes, lifts and woods in a box, through the Overpass API.

The Overpass servers are run by volunteers and shared by everyone, so this asks for as
little as it can: one query per box, answered from the cache after that; one server and one
request at a time; a User-Agent that says who's asking; and when the server says to wait,
it waits. It doesn't hop to another server to get round a limit.
Policy: https://dev.overpass-api.de/overpass-doc/en/preface/commons.html

What comes back is under the ODbL: see sources.py and the README.
"""

from __future__ import annotations

import json
import os
import time
from pathlib import Path

import requests

from ski_terrain import __version__

OVERPASS_URL = "https://overpass-api.de/api/interpreter"
HOME = "https://github.com/home-mtn/ski-terrain"
BUSY = {429, 502, 503, 504}
MAX_WAIT_S = 120.0
KEPT = "The elevation is downloaded and will be used again. To go on without OpenStreetMap, add --no-osm."


class OSMError(RuntimeError):
    """OpenStreetMap data couldn't be fetched."""


def user_agent() -> str:
    """The User-Agent sent to Overpass, which says which program is asking.

    If SKI_TERRAIN_CONTACT is set, it's added, so the server's operators can reach whoever runs this.
    """
    contact = os.environ.get("SKI_TERRAIN_CONTACT", "").strip()
    return f"ski-terrain/{__version__} (+{HOME}{'; ' + contact if contact else ''})"


def features_query(bbox_wsen: tuple[float, float, float, float]) -> str:
    """Write the Overpass query for everything this package uses in a box.

    Args:
        bbox_wsen: (west, south, east, north) in degrees.

    Returns:
        One query, in Overpass QL.
    """
    w, s, e, n = bbox_wsen
    return f"""[out:json][timeout:90][bbox:{s:.6f},{w:.6f},{n:.6f},{e:.6f}];
(
  way["piste:type"="downhill"];
  relation["piste:type"="downhill"];
  way["aerialway"];
  way["natural"="wood"];
  relation["natural"="wood"]["type"="multipolygon"];
  way["landuse"="forest"];
  relation["landuse"="forest"]["type"="multipolygon"];
);
out tags geom;"""


def _wait(retry_after: str | None, attempt: int) -> float:
    """Seconds to wait before asking again: what the server says, or 15, 30, 60..."""
    try:
        s = float(retry_after or "")
    except ValueError:
        s = 15.0 * 2**attempt
    return min(max(s, 1.0), MAX_WAIT_S)


def run_query(query: str, cache_file: Path, refresh: bool = False, attempts: int = 4, log=print) -> dict:
    """Get the answer to an Overpass query, from the cache if it's there.

    If the server is busy or can't be reached, this waits and asks again. SKI_TERRAIN_OVERPASS_URL
    sets another server.

    Args:
        query: The query, in Overpass QL.
        cache_file: Where the answer is kept.
        refresh: Ask the server even if `cache_file` is there.
        attempts: How many times to ask before giving up.
        log: Called with a message before each wait.

    Returns:
        Overpass's JSON.

    Raises:
        OSMError: If the server refuses the query, or hasn't answered after `attempts` tries.
    """
    if cache_file.exists() and not refresh:
        return json.loads(cache_file.read_text(encoding="utf-8"))
    url = os.environ.get("SKI_TERRAIN_OVERPASS_URL") or OVERPASS_URL
    why = ""
    for attempt in range(attempts):
        retry_after = None
        try:
            r = requests.post(url, data={"data": query}, headers={"User-Agent": user_agent()}, timeout=120)
            if r.status_code == 200:
                data = r.json()
                # Overpass reports running out of time or memory in a 200 answer, with part of the data
                if "error" not in data.get("remark", ""):
                    cache_file.parent.mkdir(parents=True, exist_ok=True)
                    cache_file.write_text(json.dumps(data), encoding="utf-8")
                    return data
                why = data["remark"]
            elif r.status_code in BUSY:
                why, retry_after = f"HTTP {r.status_code}", r.headers.get("Retry-After")
            else:
                raise OSMError(f"{url} refused the query (HTTP {r.status_code}). {KEPT}")
        except (requests.RequestException, ValueError) as e:
            why = ("no answer in 120 s" if isinstance(e, requests.Timeout) else
                   "the connection failed" if isinstance(e, requests.ConnectionError) else "the answer couldn't be read")
        if attempt < attempts - 1:
            s = _wait(retry_after, attempt)
            log(f"      {url}: {why}; waiting {s:.0f} s")
            time.sleep(s)
    raise OSMError(f"{url} didn't answer after {attempts} tries ({why}). Try again later. {KEPT}")
