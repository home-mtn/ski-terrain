"""Render an area as a shaded relief map with contours, woods, runs and lifts."""

from __future__ import annotations

import math
from pathlib import Path

DIFFICULTY_STYLE = {
    # difficulty: (color, label)
    "novice": ("#2ca02c", "Novice"),
    "easy": ("#2ca02c", "Easy"),
    "intermediate": ("#1f5fd6", "Intermediate"),
    "advanced": ("#111111", "Advanced"),
    "expert": ("#111111", "Expert"),
    "freeride": ("#ff8c00", "Freeride"),
    "extreme": ("#d62728", "Extreme"),
    "unknown": ("#888888", "Unknown"),
}


LABEL_POSITIONS = (0.45, 0.35, 0.55, 0.25, 0.65, 0.15, 0.75)  # places to try, as fractions of the line's length


def _label_lines(ax, lines: list, avoid: list) -> int:
    """Write names along their lines, skipping any that would cover another label.

    Args:
        ax: Axes to draw on. Its limits and aspect have to be final, because labels are measured in pixels.
        lines: (name, xy, text style) for each line, most important first.
        avoid: Texts and legends that are already on the map.

    Returns:
        The number of labels drawn.
    """
    from shapely import affinity
    from shapely.geometry import box

    from ski_terrain.data.trails import resample_polyline

    canvas = ax.figure.canvas
    canvas.draw()
    taken = [box(*item.get_window_extent().extents).buffer(4) for item in avoid]
    drawn = 0
    for name, xy, style in lines:
        px, distance = resample_polyline(ax.transData.transform(xy), 2.0)
        text = ax.text(0, 0, name, ha="center", va="center", rotation_mode="anchor", **style)
        size = text.get_window_extent()
        for f in LABEL_POSITIONS if distance[-1] > size.width else ():
            at = f * distance[-1]
            (ax0, ay0), mid, (bx0, by0) = (px[abs(distance - d).argmin()]
                                           for d in (at - size.width / 2, at, at + size.width / 2))
            angle = (math.degrees(math.atan2(by0 - ay0, bx0 - ax0)) + 90) % 180 - 90  # never upside down
            shape = affinity.rotate(box(mid[0] - size.width / 2, mid[1] - size.height / 2,
                                        mid[0] + size.width / 2, mid[1] + size.height / 2), angle)
            if not any(shape.intersects(other) for other in taken):
                text.set_position(ax.transData.inverted().transform(mid))
                text.set_rotation(angle)
                taken.append(shape)
                drawn += 1
                break
        else:
            text.remove()
    return drawn


def draw(area_dir: Path, out: Path, title: str, dpi: int = 200) -> Path:
    """Render an area to a PNG, with data credits in the corner.

    Longer runs are labeled first, and names that don't fit are left out. The axes show coordinates in the
    map projection that `info` prints.

    Args:
        area_dir: Folder of the area, such as cache/my-hill.
        out: Output file. Its folder is created if it doesn't exist.
        title: Area name to show above the map.
        dpi: Resolution of the image. The map is 12 inches wide.

    Returns:
        The path of the image.
    """
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.patheffects as pe
    import matplotlib.pyplot as plt
    import numpy as np
    from matplotlib.colors import LightSource, ListedColormap
    from matplotlib.lines import Line2D
    from matplotlib.ticker import MaxNLocator
    from shapely.geometry import LineString

    from ski_terrain.data.build import RUNS_FILE, count, load_lifts, load_meta, load_runs, load_terrain_arrays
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
    fig, ax = plt.subplots(figsize=(w_in, max(6.0, h_in)), dpi=dpi)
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

    def line_style(difficulty, lw=1.6):
        effects = [pe.Stroke(linewidth=lw + 1.6, foreground="white"), pe.Normal()]
        if difficulty == "expert":
            effects = [pe.Stroke(linewidth=lw + 2.6, foreground="#111111"),
                       pe.Stroke(linewidth=lw + 1.0, foreground="#ffd400"), pe.Normal()]
        color = DIFFICULTY_STYLE.get(difficulty, DIFFICULTY_STYLE["unknown"])[0]
        return {"color": color, "lw": lw, "path_effects": effects, "solid_capstyle": "round"}

    for r in runs:
        xy = r.centerline
        style = line_style(r.difficulty, 0.8 if r.name.startswith("Unnamed") else 1.6)
        ax.plot(xy[:, 0], xy[:, 1], zorder=5, **style)
        ax.plot(xy[0, 0], xy[0, 1], "o", color=style["color"], ms=2, zorder=5)

    j, i = np.unravel_index(np.nanargmax(z), z.shape)
    ax.plot(xs[i], ys[j], "^", color="k", ms=6, zorder=8)
    summit = ax.text(xs[i], ys[j], f"  Summit {np.nanmax(z):,.0f} m", fontsize=6, path_effects=halo, zorder=8)

    handles = [Line2D([], [], label=lab, **line_style(k)) for k, (_, lab) in DIFFICULTY_STYLE.items()
               if any(r.difficulty == k for r in runs)]
    if lifts:
        handles.append(Line2D([], [], color="#8b0000", ls="--", lw=1, label="Lift"))
    fixed = [summit]
    if handles:
        fixed.append(ax.legend(handles=handles, loc="best", fontsize=6, framealpha=0.85))
    ax.set_xlim(extent[0], extent[1])
    ax.set_ylim(extent[2], extent[3])
    ax.set_aspect("equal")
    for axis, name, origin, (low, high) in ((ax.xaxis, "East", t["origin_e"], extent[:2]),
                                            (ax.yaxis, "North", t["origin_n"], extent[2:])):
        ticks = [v for v in MaxNLocator(6, steps=[1, 2, 5, 10]).tick_values(origin + low, origin + high) if low <= v - origin <= high]
        axis.set_ticks([v - origin for v in ticks], [f"{v:,.0f} m" for v in ticks])
        axis.set_label_text(name)
    found = f": {count(len(runs), 'run')}, {count(len(lifts), 'lift')}" if (area_dir / RUNS_FILE).exists() else ""
    ax.set_title(f"{title}{found}", fontsize=10)
    credit = load_meta(area_dir)["attribution"]
    if credit:  # part of the image, so it can't get lost
        ax.text(0.005, 0.005, credit, transform=ax.transAxes, fontsize=6, zorder=20,
                bbox={"facecolor": "white", "alpha": 0.85, "edgecolor": "none", "pad": 2})
    ax.tick_params(labelsize=6)

    label = {"fontsize": 5, "path_effects": halo, "zorder": 7}
    names = [(lf.name, lf.line, {**label, "color": "#8b0000", "style": "italic"}) for lf in lifts if lf.name]
    names += [(r.name, r.centerline, {**label, "color": line_style(r.difficulty)["color"]})
              for r in sorted(runs, key=lambda r: -LineString(r.centerline).length) if not r.name.startswith("Unnamed")]
    _label_lines(ax, names, avoid=fixed)

    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=dpi, bbox_inches="tight")
    plt.close(fig)
    return out
