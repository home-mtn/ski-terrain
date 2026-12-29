import numpy as np
import pytest
from planes import InclinedPlane

from ski_terrain.interfaces import SurfaceType, TerrainSurface, surface_normal
from ski_terrain.terrain import Heightfield


def grid(nx=80, ny=60, dx=2.0, dy=2.0, x0=-40.0, y0=10.0):
    x = x0 + np.arange(nx) * dx
    y = y0 + np.arange(ny) * dy
    X, Y = np.meshgrid(x, y)  # row j = y index, row 0 = south
    return X, Y, dict(x0=x0, y0=y0, dx=dx, dy=dy)


def interior_points(hf, margin_cells=15, n=400, seed=0):
    rng = np.random.default_rng(seed)
    xmin, ymin, xmax, ymax = hf.bounds
    mx, my = margin_cells * hf.dx, margin_cells * hf.dy
    return rng.uniform(xmin + mx, xmax - mx, n), rng.uniform(ymin + my, ymax - my, n)


# --------------------------------------------------------------------------- #
# Protocol / basics
# --------------------------------------------------------------------------- #


def test_satisfies_protocol():
    X, Y, g = grid()
    hf = Heightfield.from_array(np.zeros_like(X), **g)
    assert isinstance(hf, TerrainSurface)
    assert hf.bounds == (g["x0"], g["y0"], g["x0"] + 79 * 2.0, g["y0"] + 59 * 2.0)


def test_rejects_bad_input():
    with pytest.raises(ValueError):
        Heightfield.from_array(np.zeros(5), 0, 0, 1, 1)
    with pytest.raises(ValueError):
        Heightfield.from_array(np.zeros((4, 4)), 0, 0, -1, 1)
    with pytest.raises(ValueError):
        Heightfield.from_array(np.full((4, 4), np.nan), 0, 0, 1, 1)


# --------------------------------------------------------------------------- #
# Accuracy against analytic surfaces
# --------------------------------------------------------------------------- #


def test_plane_exact_everywhere_including_edges():
    plane = InclinedPlane(slope_deg=25.0, fall_line_heading=0.7, z0=900.0)
    X, Y, g = grid(dx=1.5, dy=2.5)
    hf = Heightfield.from_array(plane.height(X, Y), **g)
    xmin, ymin, xmax, ymax = hf.bounds
    rng = np.random.default_rng(1)
    xs = rng.uniform(xmin, xmax, 500)
    ys = rng.uniform(ymin, ymax, 500)
    h, hx, hy, hxx, hxy, hyy = hf._eval_array(xs, ys)
    gx, gy = plane.gradient(0.0, 0.0)
    np.testing.assert_allclose(h, plane.height(xs, ys), atol=1e-6)
    np.testing.assert_allclose(hx, gx, atol=1e-6)
    np.testing.assert_allclose(hy, gy, atol=1e-6)
    for a in (hxx, hxy, hyy):
        np.testing.assert_allclose(a, 0.0, atol=1e-6)


def test_paraboloid_interior_exact():
    # Cubic splines reproduce quadratics exactly away from the boundary.
    X, Y, g = grid()
    a, b, c = 0.003, -0.001, 0.002
    f = lambda x, y: 500 + a * x**2 + b * x * y + c * y**2 - 0.2 * x
    hf = Heightfield.from_array(f(X, Y), **g)
    xs, ys = interior_points(hf)
    h, hx, hy, hxx, hxy, hyy = hf._eval_array(xs, ys)
    np.testing.assert_allclose(h, f(xs, ys), atol=1e-6)
    np.testing.assert_allclose(hx, 2 * a * xs + b * ys - 0.2, atol=1e-6)
    np.testing.assert_allclose(hy, b * xs + 2 * c * ys, atol=1e-6)
    np.testing.assert_allclose(hxx, 2 * a, atol=1e-6)
    np.testing.assert_allclose(hxy, b, atol=1e-6)
    np.testing.assert_allclose(hyy, 2 * c, atol=1e-6)


def test_sincos_accuracy():
    # Wavelength 60 m sampled at 2 m: ~30 samples/wavelength.
    k = 2 * np.pi / 60.0
    A = 5.0
    X, Y, g = grid(nx=120, ny=100)
    f = lambda x, y: A * np.sin(k * x) * np.cos(k * y)
    hf = Heightfield.from_array(f(X, Y), **g)
    xs, ys = interior_points(hf, n=1000)
    h, hx, hy, hxx, hxy, hyy = hf._eval_array(xs, ys)
    s, c_ = np.sin(k * xs), np.cos(k * xs)
    sy, cy = np.sin(k * ys), np.cos(k * ys)
    # Errors relative to each derivative's amplitude (A, A k, A k^2).
    assert np.max(np.abs(h - A * s * cy)) < 1e-3 * A
    assert np.max(np.abs(hx - A * k * c_ * cy)) < 5e-3 * A * k
    assert np.max(np.abs(hy - (-A * k * s * sy))) < 5e-3 * A * k
    assert np.max(np.abs(hxx - (-A * k * k * s * cy))) < 5e-2 * A * k * k
    assert np.max(np.abs(hxy - (-A * k * k * c_ * sy))) < 5e-2 * A * k * k
    assert np.max(np.abs(hyy - (-A * k * k * s * cy))) < 5e-2 * A * k * k


def test_interpolates_node_values():
    rng = np.random.default_rng(2)
    X, Y, g = grid(nx=30, ny=25)
    z = rng.normal(size=X.shape)
    hf = Heightfield.from_array(z, **g)
    np.testing.assert_allclose(hf.height(X, Y), z, atol=1e-6)
    np.testing.assert_allclose(hf.node_heights(), z, atol=1e-6)


# --------------------------------------------------------------------------- #
# Continuity (C1 and C2) across cell boundaries on rough data
# --------------------------------------------------------------------------- #


@pytest.mark.parametrize("axis", ["x", "y"])
def test_c2_continuity_across_cell_boundaries(axis):
    rng = np.random.default_rng(3)
    X, Y, g = grid(nx=30, ny=30, dx=1.0, dy=1.0, x0=0.0, y0=0.0)
    hf = Heightfield.from_array(rng.normal(scale=2.0, size=X.shape), **g)
    eps = 1e-7
    for k in range(3, 26):
        other = 7.37 + 0.5 * k  # off-knot in the other axis
        if axis == "x":
            lo, hi = hf.sample(k - eps, other), hf.sample(k + eps, other)
        else:
            lo, hi = hf.sample(other, k - eps), hf.sample(other, k + eps)
        lo, hi = np.array(lo), np.array(hi)
        # height, gradient and hessian all continuous (jumps would be O(1) for random data)
        np.testing.assert_allclose(lo, hi, atol=1e-4)


# --------------------------------------------------------------------------- #
# Scalar vs array consistency, types
# --------------------------------------------------------------------------- #


def test_scalar_and_array_paths_agree():
    rng = np.random.default_rng(4)
    X, Y, g = grid()
    hf = Heightfield.from_array(rng.normal(size=X.shape).cumsum(axis=0), **g)
    xmin, ymin, xmax, ymax = hf.bounds
    xs = np.concatenate([rng.uniform(xmin - 10, xmax + 10, 200), [xmin, xmax]])
    ys = np.concatenate([rng.uniform(ymin - 10, ymax + 10, 200), [ymin, ymax]])
    arr = hf._eval_array(xs, ys)
    for n in range(len(xs)):
        s = hf.sample(xs[n], ys[n])
        np.testing.assert_allclose(s, [a[n] for a in arr], rtol=1e-10, atol=1e-10)
        assert hf.height(xs[n], ys[n]) == pytest.approx(arr[0][n], abs=1e-10)
    # Public API shapes
    assert isinstance(hf.height(1.0, 20.0), float)
    gx, gy = hf.gradient(1.0, 20.0)
    assert isinstance(gx, float) and isinstance(gy, float)
    assert all(isinstance(v, float) for v in hf.hessian(1.0, 20.0))
    assert hf.height(xs.reshape(2, -1), ys.reshape(2, -1)).shape == (2, 101)
    gxa, gya = hf.gradient(xs, ys)
    assert gxa.shape == xs.shape
    # broadcasting
    assert hf.height(np.array([0.0, 1.0, 2.0]), 20.0).shape == (3,)


def test_queries_outside_bounds_are_clamped_and_finite():
    X, Y, g = grid()
    hf = Heightfield.from_array(0.1 * X, **g)
    xmin, ymin, xmax, ymax = hf.bounds
    assert hf.height(xmin - 1000, ymin) == pytest.approx(hf.height(xmin, ymin))
    assert np.isfinite(hf.sample(xmax + 1e6, ymax + 1e6)).all()


# --------------------------------------------------------------------------- #
# Grid convention, cache loading
# --------------------------------------------------------------------------- #


def write_area(folder, z, surface=None, x0=100.0, y0=200.0, dx=2.0, dy=2.0):
    np.savez(
        folder / "terrain.npz", z=z.astype(np.float32), x0=np.float64(x0), y0=np.float64(y0), dx=np.float64(dx), dy=np.float64(dy),
        crs="EPSG:32615", origin_e=np.float64(500000.0), origin_n=np.float64(4600000.0),
    )
    if surface is not None:
        np.savez(folder / "surface.npz", surface=surface.astype(np.uint8))


def test_row0_is_south_north_facing_slope(tmp_path):
    ny, nx = 40, 30
    j = np.arange(ny)[:, None] * np.ones((1, nx))
    z = 1000.0 - 0.5 * (j * 2.0)  # row 0 (south) highest -> slope faces north
    write_area(tmp_path, z)
    hf = Heightfield.load(tmp_path, snow_sigma_m=0.0)
    assert hf.crs == "EPSG:32615"
    assert hf.origin_e == 500000.0 and hf.origin_n == 4600000.0
    xmid = 100.0 + 15 * 2.0
    assert hf.height(xmid, 200.0) == pytest.approx(1000.0, abs=1e-4)
    assert hf.height(xmid, 210.0) < hf.height(xmid, 205.0)
    gx, gy = hf.gradient(xmid, 230.0)
    assert gx == pytest.approx(0.0, abs=1e-6)
    assert gy == pytest.approx(-0.5, abs=1e-5)
    aspect = hf.aspect_deg()
    interior = aspect[5:-5, 5:-5]
    assert np.all((interior < 1e-3) | (interior > 360 - 1e-3))  # north-facing
    np.testing.assert_allclose(hf.slope_deg()[5:-5, 5:-5], np.degrees(np.arctan(0.5)), atol=1e-4)
    n = surface_normal(hf, xmid, 230.0)
    assert n[1] > 0  # normal leans toward downhill (north)


def test_load_without_a_surface_and_without_a_cache(tmp_path):
    write_area(tmp_path, np.ones((10, 12)))
    hf = Heightfield.load(tmp_path, snow_sigma_m=1.0)
    assert hf.shape == (10, 12) and (hf.surface == SurfaceType.OFF_TRAIL).all()
    with pytest.raises(FileNotFoundError):
        Heightfield.load(tmp_path / "nope")


def test_load_with_surface_codes(tmp_path):
    z = np.zeros((10, 10))
    surf = np.zeros((10, 10), np.uint8)
    surf[:, 5:] = SurfaceType.UNGROOMED
    surf[0, 0] = SurfaceType.GROOMED
    write_area(tmp_path, z, surf, x0=0.0, y0=0.0, dx=1.0, dy=1.0)
    hf = Heightfield.load(tmp_path, snow_sigma_m=0.0)
    assert hf.surface_type(0.2, 0.2) == SurfaceType.GROOMED
    assert hf.surface_type(1.0, 3.0) == SurfaceType.OFF_TRAIL
    assert hf.surface_type(7.0, 3.0) == SurfaceType.UNGROOMED


# --------------------------------------------------------------------------- #
# Surface type, nodata
# --------------------------------------------------------------------------- #


def test_surface_type_bounds_and_types():
    X, Y, g = grid()
    hf = Heightfield.from_array(np.zeros_like(X), **g)
    xmin, ymin, xmax, ymax = hf.bounds
    st = hf.surface_type(0.0, 50.0)
    assert isinstance(st, SurfaceType) and st == SurfaceType.GROOMED
    assert hf.surface_type(xmin - 0.01, 50.0) == SurfaceType.OUT_OF_BOUNDS
    assert hf.surface_type(0.0, ymax + 0.01) == SurfaceType.OUT_OF_BOUNDS
    assert hf.surface_type(xmax, ymax) == SurfaceType.GROOMED
    arr = hf.surface_type(np.array([0.0, xmax + 5.0]), np.array([50.0, 50.0]))
    assert arr.dtype == np.uint8
    assert list(arr) == [SurfaceType.GROOMED, SurfaceType.OUT_OF_BOUNDS]


def test_nodata_filled_and_marked_out_of_bounds():
    X, Y, g = grid(nx=40, ny=40, dx=1.0, dy=1.0, x0=0.0, y0=0.0)
    z = 0.2 * X + 50.0
    z[:, :5] = np.nan  # west strip missing (typical reprojection edge)
    z[20, 20] = np.nan  # isolated hole
    hf = Heightfield.from_array(z, **g, snow_sigma_m=2.0)
    s = hf._eval_array(X, Y)
    assert all(np.isfinite(a).all() for a in s)
    assert hf.surface_type(2.0, 10.0) == SurfaceType.OUT_OF_BOUNDS
    assert hf.surface_type(20.0, 20.0) == SurfaceType.OUT_OF_BOUNDS
    assert hf.surface_type(30.0, 10.0) == SurfaceType.GROOMED
    # Hole filled close to the true plane value
    assert hf.height(20.0, 20.0) == pytest.approx(54.0, abs=0.5)


# --------------------------------------------------------------------------- #
# Snow smoothing
# --------------------------------------------------------------------------- #


def test_smoothing_preserves_plane_exactly():
    plane = InclinedPlane(slope_deg=30.0, fall_line_heading=2.0, z0=1200.0)
    X, Y, g = grid(dx=1.0, dy=1.0)
    hf = Heightfield.from_array(plane.height(X, Y), **g, snow_sigma_m=4.0)
    np.testing.assert_allclose(hf.node_heights(), plane.height(X, Y), atol=1e-6)


def test_smoothing_knocks_down_a_boulder():
    X, Y, g = grid(nx=60, ny=60, dx=1.0, dy=1.0, x0=0.0, y0=0.0)
    z = 0.3 * Y
    z[30, 30] += 2.0  # a 2 m rock
    raw = Heightfield.from_array(z, **g, snow_sigma_m=0.0)
    snowy = Heightfield.from_array(z, **g, snow_sigma_m=3.0)
    base = 0.3 * 30.0
    assert raw.height(30.0, 30.0) - base == pytest.approx(2.0, abs=1e-6)
    assert snowy.height(30.0, 30.0) - base < 0.1
    # and far from the rock the slope is untouched
    assert snowy.height(5.0, 5.0) == pytest.approx(0.3 * 5.0, abs=1e-6)


# --------------------------------------------------------------------------- #
# Rendering utilities
# --------------------------------------------------------------------------- #


def test_to_mesh_shapes_winding_and_normals():
    plane = InclinedPlane(slope_deg=20.0, fall_line_heading=0.0)
    X, Y, g = grid(nx=21, ny=11, dx=1.0, dy=1.0, x0=0.0, y0=0.0)
    hf = Heightfield.from_array(plane.height(X, Y), **g)
    v, t, n = hf.to_mesh()
    assert v.shape == (21 * 11, 3) and v.dtype == np.float32
    assert t.shape == (2 * 20 * 10, 3) and t.dtype == np.uint32
    assert n.shape == v.shape and n.dtype == np.float32
    assert t.max() < len(v)
    np.testing.assert_allclose(np.linalg.norm(n, axis=1), 1.0, atol=1e-5)
    assert np.all(n[:, 2] > 0)
    # Face normals from winding point up (+z) and match vertex normals on a plane
    a, b, c = v[t[:, 0]], v[t[:, 1]], v[t[:, 2]]
    fn = np.cross(b - a, c - a)
    assert np.all(fn[:, 2] > 0)
    fn /= np.linalg.norm(fn, axis=1, keepdims=True)
    np.testing.assert_allclose(fn, np.broadcast_to(n[0], fn.shape), atol=1e-4)
    expected = surface_normal(plane, 0.0, 0.0)
    np.testing.assert_allclose(n[0], expected, atol=1e-5)


def test_to_mesh_stride_and_bbox():
    X, Y, g = grid(nx=21, ny=11, dx=1.0, dy=1.0, x0=0.0, y0=0.0)
    hf = Heightfield.from_array(np.zeros_like(X), **g)
    v, t, _ = hf.to_mesh(stride=4)
    xs = np.unique(v[:, 0])
    ys = np.unique(v[:, 1])
    assert list(xs) == [0, 4, 8, 12, 16, 20]
    assert list(ys) == [0, 4, 8, 10]  # last row always included
    assert len(t) == 2 * 5 * 3
    v, t, _ = hf.to_mesh(bbox=(5.0, 2.0, 9.0, 6.0))
    assert v[:, 0].min() == 5 and v[:, 0].max() == 9
    assert v[:, 1].min() == 2 and v[:, 1].max() == 6
    with pytest.raises(ValueError):
        hf.to_mesh(bbox=(100.0, 100.0, 200.0, 200.0))


def test_hillshade_range_and_orientation():
    X, Y, g = grid(nx=40, ny=40, dx=1.0, dy=1.0, x0=0.0, y0=0.0)
    # Slope facing NW (downhill toward -x, +y) should be lit by NW sun more than flat ground.
    hf_nw = Heightfield.from_array(0.5 * X - 0.5 * Y, **g)
    hf_se = Heightfield.from_array(-0.5 * X + 0.5 * Y, **g)
    hf_flat = Heightfield.from_array(np.zeros_like(X), **g)
    hs = [h.hillshade()[20, 20] for h in (hf_nw, hf_flat, hf_se)]
    assert hs[0] > hs[1] > hs[2]
    assert 0.0 <= hf_nw.hillshade().min() and hf_nw.hillshade().max() <= 1.0
