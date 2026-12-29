"""Heightfield: the real-terrain implementation of interfaces.TerrainSurface.

Interpolation: uniform cubic B-spline (C2-continuous) fitted as an
*interpolating* spline. Coefficients come from scipy.ndimage.spline_filter, so
the surface passes exactly through the (snow-smoothed) node values, and height,
gradient and Hessian are evaluated analytically from the 4x4 coefficient
neighbourhood.

Grid convention (docs/format.md): z[j, i] is the value at
x = x0 + i*dx, y = y0 + j*dy, and row 0 is the SOUTHERNMOST row.

Boundary handling: before smoothing and before spline fitting, the grid is
padded by *odd reflection* (2*edge - mirror). That reproduces linear functions
exactly, so a plane stays a plane right up to the edge. Queries outside
`bounds` are clamped to the boundary for height/gradient/hessian, and
surface_type returns OUT_OF_BOUNDS.
"""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
from numpy.typing import ArrayLike, NDArray

from ski_terrain.interfaces import SurfaceType


def _ndimage():
    """scipy.ndimage, imported lazily: building a Heightfield needs it, but
    sampling one built from precomputed coefficients (load_export) doesn't."""
    from scipy import ndimage

    return ndimage

# Padding (in cells) around the coefficient grid. The B-spline prefilter's
# boundary influence decays like 0.268^k, so 12 cells is ~1e-7 relative.
_SPLINE_PAD = 12

_OOB = int(SurfaceType.OUT_OF_BOUNDS)


def _odd_reflect_pad(a: NDArray[np.float64], pad: int) -> NDArray[np.float64]:
    """Pad with odd reflection: value(-k) = 2*a[0] - a[k]. Preserves linear functions."""
    return np.pad(a, pad, mode="reflect", reflect_type="odd")


def _fill_nodata(z: NDArray[np.float64]) -> tuple[NDArray[np.float64], NDArray[np.bool_]]:
    """Replace NaN cells with the value of the nearest valid cell. Returns (filled, nodata_mask)."""
    nodata = ~np.isfinite(z)
    if not nodata.any():
        return z, nodata
    if nodata.all():
        raise ValueError("heightfield contains no valid (finite) elevation values")
    _, (jj, ii) = _ndimage().distance_transform_edt(nodata, return_indices=True)
    return z[jj, ii], nodata


def _snow_smooth(z: NDArray[np.float64], sigma_m: float, dx: float, dy: float) -> NDArray[np.float64]:
    """Gaussian smoothing with sigma in meters. Planes are preserved exactly (odd-reflect pad)."""
    if sigma_m <= 0:
        return z
    sy, sx = sigma_m / dy, sigma_m / dx
    pad = int(math.ceil(4.0 * max(sx, sy))) + 2
    zp = _odd_reflect_pad(z, pad)
    zp = _ndimage().gaussian_filter(zp, sigma=(sy, sx), mode="nearest", truncate=4.0)
    return zp[pad:-pad, pad:-pad]


# --- uniform cubic B-spline basis on t in [0, 1] ---------------------------- #


def _basis(t):
    """Weights for coefficients (i-1, i, i+1, i+2), plus their first and second t-derivatives."""
    s = 1.0 - t
    t2 = t * t
    t3 = t2 * t
    w = (s * s * s / 6.0, (3.0 * t3 - 6.0 * t2 + 4.0) / 6.0, (-3.0 * t3 + 3.0 * t2 + 3.0 * t + 1.0) / 6.0, t3 / 6.0)
    dw = (-0.5 * s * s, 0.5 * (3.0 * t2 - 4.0 * t), 0.5 * (-3.0 * t2 + 2.0 * t + 1.0), 0.5 * t2)
    ddw = (s, 3.0 * t - 2.0, 1.0 - 3.0 * t, t)
    return w, dw, ddw


class Heightfield:
    """Bare-earth ground, smoothed like snow, that can be sampled anywhere.

    Implements interfaces.TerrainSurface with a cubic B-spline, which is C2-continuous. Points without
    elevation take the height of the nearest point that has one, and are OUT_OF_BOUNDS in `surface`.

    Args:
        z: (ny, nx) elevations in meters, row 0 in the south. NaN where there's none.
        x0: Local x of z[0, 0], in meters.
        y0: Local y of z[0, 0], in meters.
        dx: Meters between columns.
        dy: Meters between rows.
        surface: (ny, nx) SurfaceType values. None gives every point `default_surface`.
        snow_sigma_m: Standard deviation of the Gaussian smoothing, in meters. 0 turns it off.
        default_surface: What every point is when `surface` is None.
        crs: Projection the local coordinates come from, such as "EPSG:32615".
        origin_e: Easting of local x = 0 in `crs`.
        origin_n: Northing of local y = 0 in `crs`.

    Raises:
        ValueError: If `z` isn't a grid of at least 2 x 2, has no elevation in it, or doesn't match
            `surface`, or if `dx` or `dy` isn't positive.

    Example:
        >>> import numpy as np
        >>> ramp = np.tile(np.arange(5) * 10.0, (4, 1))  # rises 1 m for each meter east
        >>> hill = Heightfield(ramp, x0=0, y0=0, dx=10, dy=10)
        >>> round(hill.height(15, 5), 6)
        15.0
        >>> [round(v, 6) + 0.0 for v in hill.gradient(15, 5)]
        [1.0, 0.0]
    """

    def __init__(
        self,
        z: ArrayLike,
        x0: float,
        y0: float,
        dx: float,
        dy: float,
        surface: ArrayLike | None = None,
        snow_sigma_m: float = 0.0,
        *,
        default_surface: SurfaceType = SurfaceType.GROOMED,
        crs: str | None = None,
        origin_e: float = 0.0,
        origin_n: float = 0.0,
    ) -> None:
        z = np.asarray(z, dtype=np.float64)
        if z.ndim != 2 or min(z.shape) < 2:
            raise ValueError(f"z must be 2-D with at least 2x2 cells, got shape {z.shape}")
        if dx <= 0 or dy <= 0:
            raise ValueError("dx and dy must be positive")
        self.ny, self.nx = z.shape
        self.x0, self.y0 = float(x0), float(y0)
        self.dx, self.dy = float(dx), float(dy)
        self.snow_sigma_m = float(snow_sigma_m)
        self.crs = crs
        self.origin_e = float(origin_e)
        self.origin_n = float(origin_n)

        filled, self.nodata = _fill_nodata(z)
        smoothed = _snow_smooth(filled, self.snow_sigma_m, self.dx, self.dy)

        P = _SPLINE_PAD
        self._coef = _ndimage().spline_filter(_odd_reflect_pad(smoothed, P), order=3, mode="mirror", output=np.float64)

        if surface is None:
            surf = np.full(z.shape, int(default_surface), dtype=np.uint8)
        else:
            surf = np.asarray(surface, dtype=np.uint8)
            if surf.shape != z.shape:
                raise ValueError(f"surface shape {surf.shape} != z shape {z.shape}")
            surf = surf.copy()
        surf[self.nodata] = _OOB
        self.surface = surf

        self._xmax = self.x0 + (self.nx - 1) * self.dx
        self._ymax = self.y0 + (self.ny - 1) * self.dy
        self._idx = 1.0 / self.dx
        self._idy = 1.0 / self.dy

    # ------------------------------------------------------------------ #
    # Construction
    # ------------------------------------------------------------------ #

    @classmethod
    def from_array(cls, z, x0, y0, dx, dy, surface=None, snow_sigma_m: float = 0.0, **kw) -> "Heightfield":
        """The same as calling Heightfield, whose docstring describes the arguments.

        Args:
            z: Elevations.
            x0: Local x of z[0, 0].
            y0: Local y of z[0, 0].
            dx: Meters between columns.
            dy: Meters between rows.
            surface: SurfaceType values, or None.
            snow_sigma_m: Smoothing, in meters.
            **kw: `default_surface`, `crs`, `origin_e` and `origin_n`.

        Returns:
            The heightfield.
        """
        return cls(z, x0, y0, dx, dy, surface=surface, snow_sigma_m=snow_sigma_m, **kw)

    @classmethod
    def from_coefficients(
        cls,
        coef: ArrayLike,
        x0: float,
        y0: float,
        dx: float,
        dy: float,
        surface: ArrayLike,
        snow_sigma_m: float = 0.0,
        **kw,
    ) -> "Heightfield":
        """Rebuild a heightfield from what `coefficients()` returned, without scipy.

        Exports hold these coefficients in place of elevations (export.py).

        Args:
            coef: (ny + 2P, nx + 2P) spline coefficients, where P is the padding, _SPLINE_PAD.
            x0: Local x of the first point, in meters.
            y0: Local y of the first point, in meters.
            dx: Meters between columns.
            dy: Meters between rows.
            surface: (ny, nx) SurfaceType values. OUT_OF_BOUNDS marks points without elevation.
            snow_sigma_m: The smoothing already in `coef`. It's recorded, not applied again.
            **kw: `crs`, `origin_e` and `origin_n`, as for Heightfield. Anything else is ignored.

        Returns:
            The heightfield.

        Raises:
            ValueError: If the shapes of `coef` and `surface` don't go together.
        """
        self = cls.__new__(cls)
        coef = np.asarray(coef, dtype=np.float64)
        surf = np.array(surface, dtype=np.uint8, copy=True)
        self.ny, self.nx = surf.shape
        if coef.shape != (self.ny + 2 * _SPLINE_PAD, self.nx + 2 * _SPLINE_PAD):
            raise ValueError(f"coef shape {coef.shape} doesn't match surface {surf.shape} + padding")
        self.x0, self.y0 = float(x0), float(y0)
        self.dx, self.dy = float(dx), float(dy)
        self.snow_sigma_m = float(snow_sigma_m)
        self.crs = kw.get("crs")
        self.origin_e = float(kw.get("origin_e", 0.0))
        self.origin_n = float(kw.get("origin_n", 0.0))
        self._coef = coef
        self.nodata = surf == _OOB
        self.surface = surf
        self._xmax = self.x0 + (self.nx - 1) * self.dx
        self._ymax = self.y0 + (self.ny - 1) * self.dy
        self._idx = 1.0 / self.dx
        self._idy = 1.0 / self.dy
        return self

    def coefficients(self) -> NDArray[np.float64]:
        """The padded grid of spline coefficients that `from_coefficients` takes. Not a copy."""
        return self._coef

    def crop(self, xmin: float, ymin: float, xmax: float, ymax: float) -> "Heightfield":
        """Cut out a box, clipped to `bounds` and grown to whole cells.

        The coefficients are sliced, not fitted again, so inside the crop heights and derivatives stay
        the same.

        Args:
            xmin: West edge, in local meters.
            ymin: South edge.
            xmax: East edge.
            ymax: North edge.

        Returns:
            A new heightfield in the same local coordinates.

        Raises:
            ValueError: If the box doesn't overlap this heightfield.
        """
        i0 = max(0, int(math.floor((xmin - self.x0) * self._idx)))
        j0 = max(0, int(math.floor((ymin - self.y0) * self._idy)))
        i1 = min(self.nx - 1, int(math.ceil((xmax - self.x0) * self._idx)))
        j1 = min(self.ny - 1, int(math.ceil((ymax - self.y0) * self._idy)))
        if i1 - i0 < 1 or j1 - j0 < 1:
            raise ValueError("crop box doesn't overlap the heightfield")
        P = _SPLINE_PAD
        coef = self._coef[j0 : j1 + 1 + 2 * P, i0 : i1 + 1 + 2 * P].copy()
        return Heightfield.from_coefficients(
            coef, self.x0 + i0 * self.dx, self.y0 + j0 * self.dy, self.dx, self.dy,
            self.surface[j0 : j1 + 1, i0 : i1 + 1], snow_sigma_m=self.snow_sigma_m,
            crs=self.crs, origin_e=self.origin_e, origin_n=self.origin_n,
        )

    @classmethod
    def load(cls, cache_dir: str | Path, snow_sigma_m: float = 3.0) -> "Heightfield":
        """Load a fetched area: terrain.npz, and surface.npz if there is one.

        Args:
            cache_dir: The area's folder, such as cache/my-hill.
            snow_sigma_m: Smoothing, in meters. 0 turns it off.

        Returns:
            The heightfield. Without surface.npz, all of its ground is OFF_PISTE.

        Raises:
            FileNotFoundError: If the folder has no terrain.npz.
        """
        d = Path(cache_dir)
        p = d / "terrain.npz"
        if not p.exists():
            raise FileNotFoundError(f"terrain cache not found: {p}")
        surface = None
        if (d / "surface.npz").exists():
            with np.load(d / "surface.npz", allow_pickle=False) as s:
                surface = s["surface"]
        with np.load(p, allow_pickle=False) as f:
            return cls(
                f["z"], float(f["x0"]), float(f["y0"]), float(f["dx"]), float(f["dy"]),
                surface=surface, snow_sigma_m=snow_sigma_m, default_surface=SurfaceType.OFF_PISTE,
                crs=str(f["crs"]), origin_e=float(f["origin_e"]), origin_n=float(f["origin_n"]),
            )

    # ------------------------------------------------------------------ #
    # TerrainSurface protocol
    # ------------------------------------------------------------------ #

    @property
    def bounds(self) -> tuple[float, float, float, float]:
        """(xmin, ymin, xmax, ymax) of the outermost points, in local meters."""
        return (self.x0, self.y0, self._xmax, self._ymax)

    @property
    def shape(self) -> tuple[int, int]:
        """(ny, nx): rows, then columns."""
        return (self.ny, self.nx)

    def height(self, x: ArrayLike, y: ArrayLike):
        """See TerrainSurface.height. Points outside `bounds` get the height at the edge."""
        if np.ndim(x) == 0 and np.ndim(y) == 0:
            return self._height_scalar(float(x), float(y))
        return self._eval_array(x, y)[0]

    def gradient(self, x: ArrayLike, y: ArrayLike):
        """See TerrainSurface.gradient. Points outside `bounds` get the gradient at the edge."""
        if np.ndim(x) == 0 and np.ndim(y) == 0:
            s = self.sample(float(x), float(y))
            return (s[1], s[2])
        r = self._eval_array(x, y)
        return (r[1], r[2])

    def hessian(self, x: ArrayLike, y: ArrayLike):
        """See TerrainSurface.hessian. Points outside `bounds` get the Hessian at the edge."""
        if np.ndim(x) == 0 and np.ndim(y) == 0:
            s = self.sample(float(x), float(y))
            return (s[3], s[4], s[5])
        r = self._eval_array(x, y)
        return (r[3], r[4], r[5])

    def surface_type(self, x: ArrayLike, y: ArrayLike):
        """See TerrainSurface.surface_type. This is the class of the nearest grid point."""
        if np.ndim(x) == 0 and np.ndim(y) == 0:
            x = float(x)
            y = float(y)
            if not (self.x0 <= x <= self._xmax and self.y0 <= y <= self._ymax):
                return SurfaceType.OUT_OF_BOUNDS
            i = int(round((x - self.x0) * self._idx))
            j = int(round((y - self.y0) * self._idy))
            return SurfaceType(int(self.surface[j, i]))
        x, y = np.broadcast_arrays(np.asarray(x, float), np.asarray(y, float))
        inside = (x >= self.x0) & (x <= self._xmax) & (y >= self.y0) & (y <= self._ymax)
        i = np.clip(np.rint((x - self.x0) * self._idx), 0, self.nx - 1).astype(np.intp)
        j = np.clip(np.rint((y - self.y0) * self._idy), 0, self.ny - 1).astype(np.intp)
        return np.where(inside, self.surface[j, i], np.uint8(_OOB)).astype(np.uint8)

    # ------------------------------------------------------------------ #
    # Fast scalar paths
    # ------------------------------------------------------------------ #

    def _cell(self, x: float, y: float):
        """Clamp to bounds; return padded coefficient block origin (row, col) and local t's."""
        ux = (x - self.x0) * self._idx
        uy = (y - self.y0) * self._idy
        nx1 = self.nx - 1
        ny1 = self.ny - 1
        if ux < 0.0:
            ux = 0.0
        elif ux > nx1:
            ux = float(nx1)
        if uy < 0.0:
            uy = 0.0
        elif uy > ny1:
            uy = float(ny1)
        i = int(ux)
        j = int(uy)
        if i >= nx1:
            i = nx1 - 1
        if j >= ny1:
            j = ny1 - 1
        # Coefficients for node k live at padded index k + P; block starts at node-1.
        r = j + _SPLINE_PAD - 1
        c = i + _SPLINE_PAD - 1
        return r, c, ux - i, uy - j

    def _height_scalar(self, x: float, y: float) -> float:
        r, c, tx, ty = self._cell(x, y)
        b = self._coef[r : r + 4, c : c + 4].tolist()
        sx = 1.0 - tx
        tx2 = tx * tx
        tx3 = tx2 * tx
        wx0 = sx * sx * sx
        wx1 = 3.0 * tx3 - 6.0 * tx2 + 4.0
        wx2 = -3.0 * tx3 + 3.0 * tx2 + 3.0 * tx + 1.0
        wx3 = tx3
        sy = 1.0 - ty
        ty2 = ty * ty
        ty3 = ty2 * ty
        wy = (sy * sy * sy, 3.0 * ty3 - 6.0 * ty2 + 4.0, -3.0 * ty3 + 3.0 * ty2 + 3.0 * ty + 1.0, ty3)
        h = 0.0
        for k in range(4):
            row = b[k]
            h += wy[k] * (wx0 * row[0] + wx1 * row[1] + wx2 * row[2] + wx3 * row[3])
        return h / 36.0

    def sample(self, x: float, y: float) -> tuple[float, float, float, float, float, float]:
        """See TerrainSurface.sample. The fastest way to get everything at one point."""
        r, c, tx, ty = self._cell(x, y)
        b = self._coef[r : r + 4, c : c + 4].tolist()
        (wx0, wx1, wx2, wx3), (dx0, dx1, dx2, dx3), (ex0, ex1, ex2, ex3) = _basis(tx)
        wy, dwy, ddwy = _basis(ty)
        h = hx = hy = hxx = hxy = hyy = 0.0
        for k in range(4):
            row = b[k]
            a0, a1, a2, a3 = row
            v = wx0 * a0 + wx1 * a1 + wx2 * a2 + wx3 * a3
            d = dx0 * a0 + dx1 * a1 + dx2 * a2 + dx3 * a3
            e = ex0 * a0 + ex1 * a1 + ex2 * a2 + ex3 * a3
            wk = wy[k]
            dk = dwy[k]
            h += wk * v
            hx += wk * d
            hxx += wk * e
            hy += dk * v
            hxy += dk * d
            hyy += ddwy[k] * v
        idx = self._idx
        idy = self._idy
        return (h, hx * idx, hy * idy, hxx * idx * idx, hxy * idx * idy, hyy * idy * idy)

    # ------------------------------------------------------------------ #
    # Vectorized path (same math as the scalar path)
    # ------------------------------------------------------------------ #

    def _eval_array(self, x: ArrayLike, y: ArrayLike):
        x, y = np.broadcast_arrays(np.asarray(x, float), np.asarray(y, float))
        shape = x.shape
        ux = np.clip((x.ravel() - self.x0) * self._idx, 0.0, self.nx - 1)
        uy = np.clip((y.ravel() - self.y0) * self._idy, 0.0, self.ny - 1)
        i = np.minimum(ux.astype(np.intp), self.nx - 2)
        j = np.minimum(uy.astype(np.intp), self.ny - 2)
        tx = ux - i
        ty = uy - j
        off = np.arange(4)
        rows = (j + _SPLINE_PAD - 1)[:, None] + off  # (N, 4)
        cols = (i + _SPLINE_PAD - 1)[:, None] + off
        B = self._coef[rows[:, :, None], cols[:, None, :]]  # (N, 4, 4) [k_y, k_x]
        Wx, dWx, ddWx = (np.stack(w, axis=-1) for w in _basis(tx))  # each (N, 4)
        Wy, dWy, ddWy = (np.stack(w, axis=-1) for w in _basis(ty))
        V = np.einsum("nyx,nx->ny", B, Wx)
        D = np.einsum("nyx,nx->ny", B, dWx)
        E = np.einsum("nyx,nx->ny", B, ddWx)
        h = np.einsum("ny,ny->n", Wy, V)
        hx = np.einsum("ny,ny->n", Wy, D) * self._idx
        hy = np.einsum("ny,ny->n", dWy, V) * self._idy
        hxx = np.einsum("ny,ny->n", Wy, E) * self._idx**2
        hxy = np.einsum("ny,ny->n", dWy, D) * (self._idx * self._idy)
        hyy = np.einsum("ny,ny->n", ddWy, V) * self._idy**2
        return tuple(a.reshape(shape) for a in (h, hx, hy, hxx, hxy, hyy))

    # ------------------------------------------------------------------ #
    # Grid utilities (node-aligned, row 0 = south)
    # ------------------------------------------------------------------ #

    def _node_coef_views(self):
        P = _SPLINE_PAD
        c = self._coef
        ny, nx = self.ny, self.nx
        C = c[P : P + ny, P : P + nx]
        W = c[P : P + ny, P - 1 : P - 1 + nx]
        E = c[P : P + ny, P + 1 : P + 1 + nx]
        S = c[P - 1 : P - 1 + ny, P : P + nx]
        N = c[P + 1 : P + 1 + ny, P : P + nx]
        return C, W, E, S, N

    @property
    def node_x(self) -> NDArray[np.float64]:
        """Local x of each column, in meters."""
        return self.x0 + np.arange(self.nx) * self.dx

    @property
    def node_y(self) -> NDArray[np.float64]:
        """Local y of each row, in meters, from the south."""
        return self.y0 + np.arange(self.ny) * self.dy

    def node_heights(self) -> NDArray[np.float64]:
        """(ny, nx) heights at the grid points, after smoothing. The spline passes through these."""
        P = _SPLINE_PAD
        c = self._coef[P - 1 : P + self.ny + 1, P - 1 : P + self.nx + 1]
        # Separable [1, 4, 1]/6 stencil = B-spline value at integer knots.
        t = (c[:, :-2] + 4.0 * c[:, 1:-1] + c[:, 2:]) / 6.0
        return (t[:-2, :] + 4.0 * t[1:-1, :] + t[2:, :]) / 6.0

    def node_gradient(self) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
        """(h_x, h_y) at the grid points, as two (ny, nx) arrays."""
        P = _SPLINE_PAD
        c = self._coef[P - 1 : P + self.ny + 1, P - 1 : P + self.nx + 1]
        # d/dx at knots: (c[i+1]-c[i-1])/2 along x, then [1,4,1]/6 along y.
        gx = 0.5 * (c[:, 2:] - c[:, :-2])
        gx = (gx[:-2, :] + 4.0 * gx[1:-1, :] + gx[2:, :]) / 6.0
        gy = 0.5 * (c[2:, :] - c[:-2, :])
        gy = (gy[:, :-2] + 4.0 * gy[:, 1:-1] + gy[:, 2:]) / 6.0
        return gx * self._idx, gy * self._idy

    def slope_deg(self) -> NDArray[np.float64]:
        """(ny, nx) steepness at the grid points, in degrees from flat."""
        gx, gy = self.node_gradient()
        return np.degrees(np.arctan(np.hypot(gx, gy)))

    def aspect_deg(self) -> NDArray[np.float64]:
        """The compass direction each grid point faces, which is downhill.

        Returns:
            (ny, nx) degrees clockwise from north: 0 faces north and 90 faces east. NaN where it's flat.
        """
        gx, gy = self.node_gradient()
        a = np.degrees(np.arctan2(-gx, -gy)) % 360.0
        a[(gx == 0) & (gy == 0)] = np.nan
        return a

    def hillshade(self, azimuth_deg: float = 315.0, altitude_deg: float = 45.0, z_factor: float = 1.0):
        """Shade the ground as if lit from one side.

        Args:
            azimuth_deg: Compass direction the light comes from. 315, the northwest, is usual on maps.
            altitude_deg: Height of the light above the horizon, in degrees.
            z_factor: Vertical exaggeration.

        Returns:
            (ny, nx) brightness from 0 to 1. Row 0 is in the south, so plot it with origin="lower".
        """
        gx, gy = self.node_gradient()
        gx = gx * z_factor
        gy = gy * z_factor
        az = np.radians(azimuth_deg)
        alt = np.radians(altitude_deg)
        # Light direction vector (x east, y north, z up), pointing toward the light.
        lx = math.sin(az) * math.cos(alt)
        ly = math.cos(az) * math.cos(alt)
        lz = math.sin(alt)
        norm = np.sqrt(gx * gx + gy * gy + 1.0)
        shade = (-gx * lx - gy * ly + lz) / norm
        return np.clip(shade, 0.0, 1.0)

    def to_mesh(
        self,
        stride: int = 1,
        bbox: tuple[float, float, float, float] | None = None,
    ) -> tuple[NDArray[np.float32], NDArray[np.uint32], NDArray[np.float32]]:
        """Triangle mesh of the smoothed surface, for rendering.

        Args:
            stride: Use every stride-th point. The far edges are always included.
            bbox: (xmin, ymin, xmax, ymax) to cut out, in local meters. None means everything.

        Returns:
            (vertices, triangles, normals). Vertices and normals are (N, 3) float32, row by row from the
            south and west to east in each row. Triangles are (M, 3) uint32 indices, counter-clockwise
            seen from above.

        Raises:
            ValueError: If `stride` is less than 1, or `bbox` doesn't overlap the heightfield.
        """
        if stride < 1:
            raise ValueError("stride must be >= 1")
        i0, j0, i1, j1 = 0, 0, self.nx - 1, self.ny - 1
        if bbox is not None:
            xmin, ymin, xmax, ymax = bbox
            i0 = max(0, int(math.floor((xmin - self.x0) * self._idx)))
            j0 = max(0, int(math.floor((ymin - self.y0) * self._idy)))
            i1 = min(self.nx - 1, int(math.ceil((xmax - self.x0) * self._idx)))
            j1 = min(self.ny - 1, int(math.ceil((ymax - self.y0) * self._idy)))
            if i1 - i0 < 1 or j1 - j0 < 1:
                raise ValueError("bbox does not overlap the heightfield")

        def _axis(a, b):
            idx = np.arange(a, b + 1, stride)
            if idx[-1] != b:
                idx = np.append(idx, b)
            return idx

        ii = _axis(i0, i1)
        jj = _axis(j0, j1)
        zn = self.node_heights()[np.ix_(jj, ii)]
        gx, gy = self.node_gradient()
        gx = gx[np.ix_(jj, ii)]
        gy = gy[np.ix_(jj, ii)]

        X, Y = np.meshgrid(self.x0 + ii * self.dx, self.y0 + jj * self.dy)
        verts = np.stack([X.ravel(), Y.ravel(), zn.ravel()], axis=1).astype(np.float32)
        nrm = np.stack([-gx.ravel(), -gy.ravel(), np.ones(gx.size)], axis=1)
        nrm /= np.linalg.norm(nrm, axis=1, keepdims=True)

        nxv = len(ii)
        nyv = len(jj)
        jq, iq = np.meshgrid(np.arange(nyv - 1), np.arange(nxv - 1), indexing="ij")
        v00 = (jq * nxv + iq).ravel()
        v10 = v00 + 1  # east
        v01 = v00 + nxv  # north
        v11 = v01 + 1
        tris = np.concatenate([np.stack([v00, v10, v11], 1), np.stack([v00, v11, v01], 1)]).astype(np.uint32)
        return verts, tris, nrm.astype(np.float32)

    # ------------------------------------------------------------------ #

    def nbytes(self) -> int:
        """Memory the arrays take, in bytes."""
        return int(self._coef.nbytes + self.surface.nbytes + self.nodata.nbytes)

    def __repr__(self) -> str:
        return (
            f"Heightfield({self.ny}x{self.nx}, dx={self.dx:g}, dy={self.dy:g}, "
            f"bounds={tuple(round(b, 1) for b in self.bounds)}, snow_sigma_m={self.snow_sigma_m:g})"
        )
