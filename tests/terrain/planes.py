"""A plane, whose height, slope and curvature are known exactly."""

import numpy as np

from ski_terrain.interfaces import SurfaceType


class InclinedPlane:
    """Plane descending along `fall_line_heading` at `slope_deg` degrees.

    h(x, y) = z0 - tan(slope) * (x*cos(psi) + y*sin(psi))
    where psi is the heading (CCW from +x) of the fall line.
    """

    def __init__(
        self,
        slope_deg: float = 20.0,
        fall_line_heading: float = 0.0,
        z0: float = 1000.0,
        extent: float = 5000.0,
        surface: SurfaceType = SurfaceType.GROOMED,
    ) -> None:
        self.slope = np.deg2rad(slope_deg)
        self.psi = fall_line_heading
        self.z0 = z0
        self.extent = extent
        self._surface = surface
        t = np.tan(self.slope)
        self._gx = -t * np.cos(self.psi)
        self._gy = -t * np.sin(self.psi)

    @property
    def bounds(self) -> tuple[float, float, float, float]:
        e = self.extent
        return (-e, -e, e, e)

    def height(self, x, y):
        return self.z0 + self._gx * np.asarray(x, float) + self._gy * np.asarray(y, float)

    def gradient(self, x, y):
        shape = np.broadcast(np.asarray(x), np.asarray(y)).shape
        if shape == ():
            return (float(self._gx), float(self._gy))
        return (np.full(shape, self._gx), np.full(shape, self._gy))

    def hessian(self, x, y):
        shape = np.broadcast(np.asarray(x), np.asarray(y)).shape
        if shape == ():
            return (0.0, 0.0, 0.0)
        z = np.zeros(shape)
        return (z, z.copy(), z.copy())

    def surface_type(self, x, y):
        x = np.asarray(x, float)
        y = np.asarray(y, float)
        xmin, ymin, xmax, ymax = self.bounds
        inside = (x >= xmin) & (x <= xmax) & (y >= ymin) & (y <= ymax)
        out = np.where(inside, int(self._surface), int(SurfaceType.OUT_OF_BOUNDS)).astype(np.uint8)
        if out.shape == ():
            return SurfaceType(int(out))
        return out

    def sample(self, x, y):
        return (float(self.height(x, y)), float(self._gx), float(self._gy), 0.0, 0.0, 0.0)
