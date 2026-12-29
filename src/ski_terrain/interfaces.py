"""What the modules share: surface classes, the interface of a terrain, and a run.

Coordinate frame: local metres, derived from UTM.
    x = east (m), y = north (m), z = up (m). Right-handed.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import IntEnum
from typing import Protocol, runtime_checkable

import numpy as np
from numpy.typing import ArrayLike, NDArray

# --------------------------------------------------------------------------- #
# Surfaces
# --------------------------------------------------------------------------- #


class SurfaceType(IntEnum):
    """Snow surface classification. Stored as uint8 in the terrain cache."""

    OFF_PISTE = 0  # inside the data extent but not on a mapped run
    GROOMED = 1  # mapped downhill piste, groomed (or grooming unknown)
    UNGROOMED = 2  # mapped downhill piste tagged as not groomed (moguls, glades)
    TREES = 3  # mapped woods, off any piste
    OUT_OF_BOUNDS = 255  # outside the terrain data extent


@runtime_checkable
class TerrainSurface(Protocol):
    """Ground you can query at any point: a real heightfield or an analytic test surface.

    All query methods accept scalars or broadcastable arrays of x, y (local metres)
    and return floats or arrays of the broadcast shape. Scalar in -> Python/numpy
    scalar out.

    The surface is a graph z = h(x, y). Implementations must provide a height
    that is C1-continuous (continuous gradient) so normals don't jitter; C2
    (continuous Hessian) is preferred, for a smooth curvature.
    """

    @property
    def bounds(self) -> tuple[float, float, float, float]:
        """(xmin, ymin, xmax, ymax) of the valid region in local metres."""
        ...

    def height(self, x: ArrayLike, y: ArrayLike) -> float | NDArray[np.float64]:
        """Surface elevation h(x, y) in metres."""
        ...

    def gradient(self, x: ArrayLike, y: ArrayLike) -> tuple:
        """(dh/dx, dh/dy). Dimensionless slopes."""
        ...

    def hessian(self, x: ArrayLike, y: ArrayLike) -> tuple:
        """(d2h/dx2, d2h/dxdy, d2h/dy2) in 1/m."""
        ...

    def surface_type(self, x: ArrayLike, y: ArrayLike) -> SurfaceType | NDArray[np.uint8]:
        """Snow surface class at (x, y). OUT_OF_BOUNDS outside `bounds`."""
        ...

    def sample(self, x: float, y: float) -> tuple[float, float, float, float, float, float]:
        """Fused SCALAR query: (h, hx, hy, hxx, hxy, hyy) at one point.

        Must agree with height/gradient/hessian. One call instead of three, for hot loops.
        """
        ...


def surface_normal(terrain: TerrainSurface, x: float, y: float) -> NDArray[np.float64]:
    """Unit upward normal of z = h(x, y): normalize(-h_x, -h_y, 1)."""
    hx, hy = terrain.gradient(x, y)
    n = np.array([-float(hx), -float(hy), 1.0])
    return n / np.linalg.norm(n)


# --------------------------------------------------------------------------- #
# Runs
# --------------------------------------------------------------------------- #


@dataclass
class Run:
    """A named downhill run, in the local metric frame.

    difficulty uses OSM piste:difficulty values:
        novice | easy | intermediate | advanced | expert | freeride | extreme | unknown
    """

    id: str  # stable id, e.g. "osm:way/123456" or "osm:merged/<name>"
    name: str
    difficulty: str
    grooming: str | None  # OSM piste:grooming value, or None if untagged
    centerline: NDArray[np.float64]  # (N, 2) local x, y, ordered top -> bottom
    polygon: NDArray[np.float64] | None = None  # (M, 2) outline if mapped as an area
    osm_ids: list[str] = field(default_factory=list)  # source OSM elements
