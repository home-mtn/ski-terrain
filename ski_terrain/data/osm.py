"""Download trails, lifts and woods from OpenStreetMap through the Overpass API.

The public Overpass servers are run by volunteers, so this module goes easy on them. It sends one query
per bounding box, saves the response, identifies itself in the User-Agent, and waits as long as the
server asks. It never switches to another server to get around a rate limit.
Usage policy: https://dev.overpass-api.de/overpass-doc/en/preface/commons.html

The data is under the ODbL. See DataUsage.md.

Definitions:
    Overpass API: A web service for searching OpenStreetMap data.
    Overpass QL: The query language of the Overpass API.
    Open Database License (ODbL): A license that lets anyone use and change a database, as long as
        they give credit and share the changed database under the same license.
    User-Agent: An HTTP header that says which program is making a request.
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
KEPT = "The elevation is already downloaded. To finish without OpenStreetMap, run the command again without --osm."


class OSMError(RuntimeError):
    """Raised when OpenStreetMap data can't be downloaded."""


def user_agent() -> str:
    """Return the User-Agent for Overpass requests.

    Includes SKI_TERRAIN_CONTACT if it's set, so server operators can contact you.
    """
    contact = os.environ.get("SKI_TERRAIN_CONTACT", "").strip()
    return f"ski-terrain/{__version__} (+{HOME}{'; ' + contact if contact else ''})"


def features_query(bbox_wsen: tuple[float, float, float, float]) -> str:
    """Build the Overpass QL query for all trails, lifts and woods in a box.

    Args:
        bbox_wsen: (west, south, east, north) in degrees.

    Returns:
        The query text.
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
    """Return how many seconds to wait: the Retry-After value, or 15, 30, 60 and so on."""
    try:
        s = float(retry_after or "")
    except ValueError:
        s = 15.0 * 2**attempt
    return min(max(s, 1.0), MAX_WAIT_S)


def run_query(query: str, cache_file: Path, refresh: bool = False, attempts: int = 4, log=print) -> dict:
    """Run an Overpass query, or return the saved response.

    Waits and retries if the server is busy or unreachable. Set SKI_TERRAIN_OVERPASS_URL to use a
    different server.

    Args:
        query: Overpass QL query.
        cache_file: Where to save the response.
        refresh: Query the server even if `cache_file` exists.
        attempts: Maximum number of requests.
        log: Function that receives a message before each wait.

    Returns:
        The parsed JSON response.

    Raises:
        OSMError: If the server rejects the query, or every attempt fails.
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
