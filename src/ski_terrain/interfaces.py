"""Types shared by the rest of the package.

Coordinates are local meters offset from UTM: x is east, y is north and z is up.

Definitions:
    OpenStreetMap (OSM): A free map of the world that anyone can edit.
    Universal Transverse Mercator (UTM): A set of map projections that splits the world into 60
        zones and measures positions in meters.
    Gradient: The slope of a surface along each axis. It points in the steepest uphill direction.
    Hessian: The second derivatives of a surface, which describe how it curves.
    Normal: A vector that points straight out from a surface.
    C1 and C2 continuity: A surface is C1 if its slope has no sudden jumps, and C2 if its curvature
        doesn't either.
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
    """Snow surface at a point, stored as uint8."""

    OFF_TRAIL = 0  # inside the data extent but not on a mapped run
    GROOMED = 1  # mapped downhill trail, groomed (or grooming unknown)
    UNGROOMED = 2  # mapped downhill trail tagged as not groomed (moguls, glades)
    TREES = 3  # mapped woods, off any trail
    OUT_OF_BOUNDS = 255  # outside the terrain data extent


@runtime_checkable
class TerrainSurface(Protocol):
    """Interface for terrain that can be sampled at any (x, y).

    `Heightfield` implements it for real terrain, and the tests implement it with formulas.

    Coordinates are local meters. All methods except `sample` accept scalars or arrays that broadcast
    together, and return a scalar or an array to match.

    The gradient must be continuous (C1), or surface normals will jitter. A continuous Hessian (C2) is
    better, because it also keeps curvature smooth.
    """

    @property
    def bounds(self) -> tuple[float, float, float, float]:
        """Extent of the terrain as (xmin, ymin, xmax, ymax), in local meters."""
        ...

    def height(self, x: ArrayLike, y: ArrayLike) -> float | NDArray[np.float64]:
        """Return the elevation in meters.

        Args:
            x: Meters east of the local origin.
            y: Meters north of the local origin.

        Returns:
            Elevation in meters.
        """
        ...

    def gradient(self, x: ArrayLike, y: ArrayLike) -> tuple:
        """Return the first derivatives of the elevation.

        Args:
            x: Meters east of the local origin.
            y: Meters north of the local origin.

        Returns:
            (dh/dx, dh/dy), unitless. The vector points uphill.
        """
        ...

    def hessian(self, x: ArrayLike, y: ArrayLike) -> tuple:
        """Return the second derivatives of the elevation.

        Args:
            x: Meters east of the local origin.
            y: Meters north of the local origin.

        Returns:
            (d2h/dx2, d2h/dxdy, d2h/dy2), in 1/m.
        """
        ...

    def surface_type(self, x: ArrayLike, y: ArrayLike) -> SurfaceType | NDArray[np.uint8]:
        """Return the snow surface.

        Args:
            x: Meters east of the local origin.
            y: Meters north of the local origin.

        Returns:
            A SurfaceType for scalars, or a uint8 array. OUT_OF_BOUNDS outside `bounds`.
        """
        ...

    def sample(self, x: float, y: float) -> tuple[float, float, float, float, float, float]:
        """Return the height, gradient and Hessian at one point.

        Faster than three separate calls, for use in tight loops. The results must match `height`,
        `gradient` and `hessian`.

        Args:
            x: Meters east of the local origin. Scalar only.
            y: Meters north of the local origin. Scalar only.

        Returns:
            (h, h_x, h_y, h_xx, h_xy, h_yy).
        """
        ...


def surface_normal(terrain: TerrainSurface, x: float, y: float) -> NDArray[np.float64]:
    """Compute the upward unit normal at a point.

    Args:
        terrain: Terrain to sample.
        x: Meters east of the local origin. Scalar only.
        y: Meters north of the local origin. Scalar only.

    Returns:
        Array of 3: the normalized vector (-h_x, -h_y, 1).
    """
    hx, hy = terrain.gradient(x, y)
    n = np.array([-float(hx), -float(hy), 1.0])
    return n / np.linalg.norm(n)


# --------------------------------------------------------------------------- #
# Runs
# --------------------------------------------------------------------------- #


@dataclass
class Run:
    """A downhill ski run.

    Attributes:
        id: Stable id, such as "osm:way/123456" or "osm:merged/<name>".
        name: Name of the run, or "Unnamed <difficulty> #k".
        difficulty: OSM piste:difficulty value: novice, easy, intermediate, advanced, expert,
            freeride, extreme or unknown.
        grooming: OSM piste:grooming value, or None if untagged.
        centerline: (N, 2) points in local meters, ordered top to bottom.
        polygon: (M, 2) outline in local meters, or None if the run isn't mapped as an area.
        osm_ids: OSM elements that make up the run.
    """

    id: str
    name: str
    difficulty: str
    grooming: str | None
    centerline: NDArray[np.float64]
    polygon: NDArray[np.float64] | None = None
    osm_ids: list[str] = field(default_factory=list)
