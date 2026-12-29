import numpy as np
import pytest
import rasterio
from affine import Affine
from pyproj import Transformer

from ski_terrain.data.dem import Grid, bilinear_sampler, load_dem_to_grid, make_grid

UTM = "EPSG:32615"


def test_make_grid_origin_math():
    g = make_grid((532_150.3, 4_585_020.7, 533_000.0, 4_586_001.0), 2.0, UTM)
    assert (g.origin_e, g.origin_n) == (532_100.0, 4_585_000.0)
    assert (g.x0, g.y0, g.dx, g.dy) == (1.0, 1.0, 2.0, 2.0)
    assert g.nx == 450 and g.ny == 501
    xmin, ymin, xmax, ymax = g.projected_bounds()
    assert xmin == 532_100.0 and ymin == 4_585_000.0
    assert xmax >= 533_000.0 and ymax >= 4_586_001.0
    # cell [0,0] center in local coords
    assert g.xs()[0] == 1.0 and g.ys()[0] == 1.0


def _write_tif(path, arr, transform, crs):
    with rasterio.open(path, "w", driver="GTiff", height=arr.shape[0], width=arr.shape[1], count=1,
                       dtype="float32", crs=crs, transform=transform, nodata=np.nan) as ds:
        ds.write(arr.astype(np.float32), 1)


def _small_grid() -> Grid:
    return make_grid((532_100.0, 4_585_000.0, 532_300.0, 4_585_400.0), 2.0, UTM)


def test_reproject_same_crs_flips_row0_to_south(tmp_path):
    # North-up source in UTM covering the grid with margin; z rises to the north.
    E0, N1, res = 532_000.0, 4_585_500.0, 1.0
    rows, cols = 600, 400
    E = E0 + (np.arange(cols) + 0.5) * res
    N = N1 - (np.arange(rows) + 0.5) * res
    EE, NN = np.meshgrid(E, N)
    z = 1000.0 + 0.1 * (NN - 4_585_000.0) + 0.01 * (EE - 532_000.0)
    tif = tmp_path / "utm.tif"
    _write_tif(tif, z, Affine(res, 0, E0, 0, -res, N1), UTM)

    g = _small_grid()
    out = load_dem_to_grid(tif, g)
    assert out.shape == (g.ny, g.nx) and out.dtype == np.float32
    assert out[0].mean() < out[-1].mean()  # row 0 = south = low
    ge = g.origin_e + g.xs()[None, :]
    gn = g.origin_n + g.ys()[:, None]
    expected = 1000.0 + 0.1 * (gn - 4_585_000.0) + 0.01 * (ge - 532_000.0)
    np.testing.assert_allclose(out, expected, atol=1e-3)


def test_reproject_from_albers_5070(tmp_path):
    # Source in EPSG:5070 (what 3DEP serves), field linear in 5070 coordinates.
    g = _small_grid()
    to5070 = Transformer.from_crs(UTM, "EPSG:5070", always_xy=True)
    xmin, ymin, xmax, ymax = to5070.transform_bounds(*g.projected_bounds(), densify_pts=21)
    pad, res = 100.0, 1.0
    X0, Y1 = xmin - pad, ymax + pad
    cols, rows = int((xmax - xmin + 2 * pad) / res), int((ymax - ymin + 2 * pad) / res)
    X = X0 + (np.arange(cols) + 0.5) * res
    Y = Y1 - (np.arange(rows) + 0.5) * res
    XX, YY = np.meshgrid(X, Y)
    f = lambda x, y: 500.0 + 0.05 * (x - xmin) + 0.2 * (y - ymin)  # noqa: E731
    tif = tmp_path / "albers.tif"
    _write_tif(tif, f(XX, YY), Affine(res, 0, X0, 0, -res, Y1), "EPSG:5070")

    out = load_dem_to_grid(tif, g)
    ge, gn = np.meshgrid(g.origin_e + g.xs(), g.origin_n + g.ys())
    ax, ay = to5070.transform(ge, gn)
    np.testing.assert_allclose(out, f(ax, ay), atol=0.02)
    assert not np.isnan(out).any()


def test_bilinear_sampler_matches_grid_convention():
    ny, nx, d = 5, 4, 2.0
    x0, y0 = 1.0, 1.0
    ys = y0 + np.arange(ny) * d
    xs = x0 + np.arange(nx) * d
    z = (10 * ys[:, None] + xs[None, :]).astype(np.float32)
    z[0, 0] = np.nan  # nodata gets nearest-filled
    elev = bilinear_sampler(z, x0, y0, d, d)
    assert elev(5.0, 7.0) == pytest.approx(75.0)
    assert elev(4.0, 6.0) == pytest.approx(64.0)
    np.testing.assert_allclose(elev(np.array([3.0, 5.0]), np.array([3.0, 9.0])), [33.0, 95.0])
    assert np.isfinite(elev(1.0, 1.0))
