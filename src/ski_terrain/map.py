"""Draw a fetched area: shaded relief, contours, woods, runs and lifts, with the credits on it."""

from __future__ import annotations

from pathlib import Path

DIFFICULTY_STYLE = {
    # difficulty: (colour, label)
    "novice": ("#2ca02c", "novice"),
    "easy": ("#2ca02c", "easy (green)"),
    "intermediate": ("#1f5fd6", "intermediate (blue)"),
    "advanced": ("#111111", "advanced (black)"),
    "expert": ("#111111", "expert (double black)"),
    "freeride": ("#ff8c00", "freeride"),
    "extreme": ("#d62728", "extreme"),
    "unknown": ("#888888", "unknown"),
}


def draw(area_dir: Path, out: Path, title: str, dpi: int = 200) -> Path:
    """Draw a fetched area as a PNG, with the credits on the picture.

    Args:
        area_dir: The area's folder, such as cache/my-hill.
        out: File to write. Its folder is made if it isn't there.
        title: What to call the area in the title.
        dpi: Dots per inch. The map is 12 inches wide.

    Returns:
        `out`.
    """
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.patheffects as pe
    import matplotlib.pyplot as plt
    import numpy as np
    from matplotlib.colors import LightSource, ListedColormap
    from matplotlib.lines import Line2D

    from ski_terrain.data.build import RUNS_FILE, count, load_lifts, load_meta, load_runs, load_terrain_arrays
    from ski_terrain.data.pistes import resample_polyline
    from ski_terrain.interfaces import SurfaceType

    t = load_terrain_arrays(area_dir)
    z = t["z"]
    runs = load_runs(area_dir)
    lifts = load_lifts(area_dir)
    ny, nx = z.shape
    x0, y0, dx, dy = t["x0"], t["y0"], t["dx"], t["dy"]
    extent = (x0 - dx / 2, x0 + (nx - 0.5) * dx, y0 - dy / 2, y0 + (ny - 0.5) * dy)

    zf = np.where(np.isnan(z), np.nanmin(z), z)
    ls = LightSource(azdeg=315, altdeg=40)
    # LightSource assumes row 0 = top (north); our row 0 = south, so shade the flipped array.
    shade = np.flipud(ls.hillshade(np.flipud(zf), vert_exag=1.5, dx=dx, dy=dy))

    w_in = 12.0
    h_in = w_in * (extent[3] - extent[2]) / (extent[1] - extent[0])
    fig, ax = plt.subplots(figsize=(w_in, max(6.0, h_in)))
    ax.imshow(shade, cmap="gray", origin="lower", extent=extent, vmin=0, vmax=1, interpolation="bilinear")
    ax.imshow(zf, cmap="terrain", origin="lower", extent=extent, alpha=0.25, interpolation="bilinear")
    xs = x0 + np.arange(nx) * dx
    ys = y0 + np.arange(ny) * dy
    step = max(1, int(round(10.0 / dx)))
    cs = ax.contour(xs[::step], ys[::step], zf[::step, ::step], levels=np.arange(np.floor(np.nanmin(z) / 50) * 50, np.nanmax(z) + 50, 50),
                    colors="k", linewidths=0.3, alpha=0.35)
    ax.clabel(cs, cs.levels[::2], fontsize=4, fmt="%d")

    if t["surface"] is not None:
        s = t["surface"].astype(float)
        trees = np.ma.masked_where(s != SurfaceType.TREES, s)
        ax.imshow(trees, cmap=ListedColormap(["#2f6b3a"]), origin="lower", extent=extent, alpha=0.30,
                  interpolation="nearest")
        mask = np.ma.masked_where(~np.isin(s, [SurfaceType.GROOMED, SurfaceType.UNGROOMED]), s)
        cmap = ListedColormap(["#5ec8ff", "#c38bff"])
        ax.imshow(mask, cmap=cmap, origin="lower", extent=extent, alpha=0.30, vmin=1, vmax=2,
                  interpolation="nearest")

    halo = [pe.withStroke(linewidth=2.2, foreground="white")]
    for lf in lifts:
        ax.plot(lf.line[:, 0], lf.line[:, 1], "--", color="#8b0000", lw=1.0, zorder=4)
        ax.plot(lf.line[[0, -1], 0], lf.line[[0, -1], 1], "s", color="#8b0000", ms=2.5, zorder=4)
        if lf.name:
            m = lf.line[len(lf.line) // 2]
            ax.text(m[0], m[1], lf.name, fontsize=4.5, color="#8b0000", style="italic",
                    path_effects=halo, zorder=6)

    for r in runs:
        col, _ = DIFFICULTY_STYLE.get(r.difficulty, DIFFICULTY_STYLE["unknown"])
        xy = r.centerline
        lw = 1.6 if not r.name.startswith("Unnamed") else 0.8
        effects = [pe.Stroke(linewidth=lw + 1.6, foreground="white"), pe.Normal()]
        if r.difficulty == "expert":
            effects = [pe.Stroke(linewidth=lw + 2.6, foreground="#111111"),
                       pe.Stroke(linewidth=lw + 1.0, foreground="#ffd400"), pe.Normal()]
        ax.plot(xy[:, 0], xy[:, 1], color=col, lw=lw, zorder=5, path_effects=effects,
                solid_capstyle="round")
        ax.plot(xy[0, 0], xy[0, 1], "o", color=col, ms=2, zorder=5)
        if not r.name.startswith("Unnamed") and len(xy) > 1:
            pts, _ = resample_polyline(xy, 5.0)
            m = pts[int(len(pts) * 0.4)]
            ax.text(m[0], m[1], r.name, fontsize=4.5, color=col if col != "#111111" else "k",
                    path_effects=halo, zorder=7, ha="center", va="center")

    j, i = np.unravel_index(np.nanargmax(z), z.shape)
    ax.plot(xs[i], ys[j], "^", color="k", ms=6, zorder=8)
    ax.text(xs[i], ys[j], f"  summit {np.nanmax(z):.0f} m", fontsize=6, path_effects=halo, zorder=8)

    handles = [Line2D([], [], color=c, lw=2, label=lab) for k, (c, lab) in DIFFICULTY_STYLE.items()
               if any(r.difficulty == k for r in runs)]
    handles.append(Line2D([], [], color="#8b0000", ls="--", lw=1, label="lift"))
    ax.legend(handles=handles, loc="lower right", fontsize=6, framealpha=0.85)
    ax.set_xlim(extent[0], extent[1])
    ax.set_ylim(extent[2], extent[3])
    ax.set_aspect("equal")
    ax.set_xlabel(f"x east (m, local; origin E {t['origin_e']:.0f})")
    ax.set_ylabel(f"y north (m, local; origin N {t['origin_n']:.0f})")
    known = (area_dir / RUNS_FILE).exists()
    found = f"{count(len(runs), 'run')}, {count(len(lifts), 'lift')}" if known else "without OpenStreetMap"
    ax.set_title(f"{title}: {found}  ({t['crs']}, {dx:g} m grid)", fontsize=8)
    credit = load_meta(area_dir)["attribution"]
    if credit:  # on the picture itself, so it goes wherever the picture goes
        ax.text(0.005, 0.005, credit, transform=ax.transAxes, fontsize=6, zorder=20,
                bbox={"facecolor": "white", "alpha": 0.85, "edgecolor": "none", "pad": 2})
    ax.tick_params(labelsize=6)

    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=dpi, bbox_inches="tight")
    plt.close(fig)
    return out
