"""What the modules share: surface classes, the interface of a terrain, and a run.

Coordinate frame: local meters, derived from UTM.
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
    """The kind of snow at a point. Stored as uint8 in surface.npz."""

    OFF_PISTE = 0  # inside the data extent but not on a mapped run
    GROOMED = 1  # mapped downhill piste, groomed (or grooming unknown)
    UNGROOMED = 2  # mapped downhill piste tagged as not groomed (moguls, glades)
    TREES = 3  # mapped woods, off any piste
    OUT_OF_BOUNDS = 255  # outside the terrain data extent


@runtime_checkable
class TerrainSurface(Protocol):
    """Ground you can query at any point: a real heightfield or an analytic test surface.

    The surface is a graph z = h(x, y), in local meters. Every method but `sample` takes scalars, or
    arrays of x and y that broadcast together. Scalars give a scalar back, and arrays give an array of
    the broadcast shape.

    Implementations must provide a height that is C1-continuous (continuous gradient) so normals don't
    jitter. C2 (continuous Hessian) is preferred, for a smooth curvature.
    """

    @property
    def bounds(self) -> tuple[float, float, float, float]:
        """The area with ground in it, as (xmin, ymin, xmax, ymax) in local meters."""
        ...

    def height(self, x: ArrayLike, y: ArrayLike) -> float | NDArray[np.float64]:
        """Elevation of the surface.

        Args:
            x: Meters east.
            y: Meters north.

        Returns:
            h(x, y) in meters.
        """
        ...

    def gradient(self, x: ArrayLike, y: ArrayLike) -> tuple:
        """Slope of the surface along each axis.

        Args:
            x: Meters east.
            y: Meters north.

        Returns:
            (dh/dx, dh/dy), as rise over run. They point uphill.
        """
        ...

    def hessian(self, x: ArrayLike, y: ArrayLike) -> tuple:
        """Curvature of the surface: its second derivatives.

        Args:
            x: Meters east.
            y: Meters north.

        Returns:
            (d2h/dx2, d2h/dxdy, d2h/dy2) in 1/m.
        """
        ...

    def surface_type(self, x: ArrayLike, y: ArrayLike) -> SurfaceType | NDArray[np.uint8]:
        """The kind of snow at a point.

        Args:
            x: Meters east.
            y: Meters north.

        Returns:
            A SurfaceType, or an array of their uint8 values. OUT_OF_BOUNDS outside `bounds`.
        """
        ...

    def sample(self, x: float, y: float) -> tuple[float, float, float, float, float, float]:
        """Height, gradient and Hessian at one point, in one call. Made for hot loops.

        It must agree with `height`, `gradient` and `hessian`.

        Args:
            x: Meters east. A scalar.
            y: Meters north. A scalar.

        Returns:
            (h, h_x, h_y, h_xx, h_xy, h_yy).
        """
        ...


def surface_normal(terrain: TerrainSurface, x: float, y: float) -> NDArray[np.float64]:
    """Unit normal of the surface, pointing up.

    Args:
        terrain: The surface.
        x: Meters east. A scalar.
        y: Meters north. A scalar.

    Returns:
        (-h_x, -h_y, 1), scaled to length 1.
    """
    hx, hy = terrain.gradient(x, y)
    n = np.array([-float(hx), -float(hy), 1.0])
    return n / np.linalg.norm(n)


# --------------------------------------------------------------------------- #
# Runs
# --------------------------------------------------------------------------- #


@dataclass
class Run:
    """A downhill run, in local meters.

    Attributes:
        id: Stable id, such as "osm:way/123456" or "osm:merged/<name>".
        name: The run's name, or "Unnamed <difficulty> #k".
        difficulty: OpenStreetMap's piste:difficulty: novice, easy, intermediate, advanced, expert,
            freeride, extreme or unknown.
        grooming: OpenStreetMap's piste:grooming, or None if it isn't tagged.
        centerline: (N, 2) points, from top to bottom.
        polygon: (M, 2) outline, if the run is mapped as an area.
        osm_ids: The OpenStreetMap elements it was made from.
    """

    id: str
    name: str
    difficulty: str
    grooming: str | None
    centerline: NDArray[np.float64]
    polygon: NDArray[np.float64] | None = None
    osm_ids: list[str] = field(default_factory=list)
