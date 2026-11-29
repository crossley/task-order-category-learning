"""Figures 1-5 (figures/*.pdf and .png).

  fig_structures           Figure 1: example stimuli of the three category structures
  fig_1RB_orders, ...      Figures 2-4: Kaplan-Meier curves by group and the posterior
                           hazard ratio of every pair of groups, one figure per task
  fig_strategy_heatmap     Figure 5: final strategies by task and task order
"""

import common as c  # first: sets the cache directories  # noqa: I001

import arviz as az
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.gridspec import GridSpec, GridSpecFromSubplotSpec  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.offsetbox import AnnotationBbox, DrawingArea, HPacker, TextArea, VPacker  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402
from matplotlib.transforms import ScaledTranslation  # noqa: E402
from PIL import Image  # noqa: E402

HR_TICKS = (0.25, 0.5, 1.0, 2.0, 4.0)
HR_LIMITS = (0.1, 12.0)
N_BINS = 44
LATER_GREY = "#9A9A9A"


def set_style():
    plt.rcParams.update({
        "font.family": "sans-serif", "font.size": 8.5, "axes.titlesize": 10, "axes.labelsize": 9,
        "xtick.labelsize": 8, "ytick.labelsize": 8, "legend.fontsize": 8, "legend.title_fontsize": 8,
        "axes.linewidth": 0.7, "axes.spines.top": False, "axes.spines.right": False, "axes.grid": False,
        "pdf.fonttype": 42, "ps.fonttype": 42,
    })


def save(fig, stem, dpi=600):
    for ext, kw in (("png", {"dpi": dpi}), ("pdf", {})):
        fig.savefig(c.FIGURES / f"{stem}.{ext}", facecolor="white", **kw)
    plt.close(fig)
    print("Saved", c.FIGURES / f"{stem}.pdf")


def tag(fig, ax, letter, dx=-0.06, fontsize=10):
    pos = ax.get_position()
    fig.text(pos.x0 + dx, pos.y1 + 0.012, letter, fontsize=fontsize, fontweight="bold", ha="left", va="bottom")


# ------------------------------------------------------------------ Figure 1
II_A_VALUES = {"size": "small", "colour": "blue", "shape": "circle"}  # number is irrelevant


def stim(number, size, colour, shape):
    return {"number": number, "size": size, "colour": colour, "shape": shape}


def n_favour_a(s):
    return sum(s[f] == v for f, v in II_A_VALUES.items())


STRUCTURES = [
    {"letter": "A", "name": "1RB", "rule": lambda s: "A" if s["size"] == "small" else "B",
     "desc": {"A": "Small", "B": "Large"},
     "A": [stim(1, "small", "blue", "circle"), stim(2, "small", "yellow", "square"),
           stim(1, "small", "yellow", "circle"), stim(2, "small", "blue", "square")],
     "B": [stim(2, "large", "yellow", "circle"), stim(1, "large", "blue", "square"),
           stim(2, "large", "blue", "circle"), stim(1, "large", "yellow", "square")]},
    {"letter": "B", "name": "2RB",
     "rule": lambda s: "A" if (s["size"], s["colour"]) in {("small", "blue"), ("large", "yellow")} else "B",
     "desc": {"A": "Small and blue, or large and yellow", "B": "Small and yellow, or large and blue"},
     "A": [stim(2, "small", "blue", "circle"), stim(1, "small", "blue", "square"),
           stim(1, "large", "yellow", "circle"), stim(2, "large", "yellow", "square")],
     "B": [stim(1, "small", "yellow", "square"), stim(2, "small", "yellow", "circle"),
           stim(2, "large", "blue", "square"), stim(1, "large", "blue", "circle")]},
    {"letter": "C", "name": "II", "rule": lambda s: "A" if n_favour_a(s) >= 2 else "B",
     "desc": {"A": "At least two of small, blue, circle", "B": "At least two of large, yellow, square"},
     "A": [stim(1, "small", "blue", "circle"), stim(2, "large", "blue", "circle"),
           stim(1, "small", "yellow", "circle"), stim(2, "small", "blue", "square")],
     "B": [stim(2, "large", "yellow", "square"), stim(1, "small", "yellow", "square"),
           stim(2, "large", "blue", "square"), stim(1, "large", "yellow", "circle")],
     "counts": True},
]


def image_index(s):
    """Image number (1-16) of a stimulus: bits of (number - 1) are number, size, colour, shape."""
    return 1 + (s["number"] == 2) + 2 * (s["size"] == "small") + 4 * (s["colour"] == "yellow") + 8 * (s["shape"] == "square")


def figure_structures():
    for row in STRUCTURES:  # every drawn example follows its structure's rule
        for cat in "AB":
            assert all(row["rule"](s) == cat for s in row[cat])
    tile, gap, cat_gap, left, n = 0.58, 0.12, 0.55, 0.42, 4
    block_w = n * tile + (n - 1) * gap
    width = c.FULL_WIDTH
    left += (width - (left + 2 * block_w + cat_gap)) / 2
    x_blocks = {"A": left, "B": left + block_w + cat_gap}
    row_h = 1.36
    height = len(STRUCTURES) * row_h + 0.08
    fig = plt.figure(figsize=(width, height))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, width)
    ax.set_ylim(0, height)
    ax.set_aspect("equal")
    ax.axis("off")
    for i, row in enumerate(STRUCTURES):
        top = height - 0.06 - i * row_h
        ax.text(0.05, top, row["letter"], fontsize=11, fontweight="bold", ha="left", va="top")
        y_head = top - 0.02
        y_desc = y_head - 0.2
        y_tiles = y_desc - 0.2 - tile
        for cat in "AB":
            xb = x_blocks[cat]
            ax.text(xb + block_w / 2, y_head, f"Category {cat}", fontsize=9.5, fontweight="bold", ha="center", va="top")
            ax.text(xb + block_w / 2, y_desc, row["desc"][cat], fontsize=8.5, ha="center", va="top")
            for k, s in enumerate(row[cat]):
                x0 = xb + k * (tile + gap)
                img = np.asarray(Image.open(c.STIM_DIR / f"{image_index(s)}.png").convert("RGB"))
                ax.imshow(img, extent=(x0, x0 + tile, y_tiles, y_tiles + tile), interpolation="lanczos", zorder=2)
                if row.get("counts"):
                    k_own = n_favour_a(s) if cat == "A" else 3 - n_favour_a(s)
                    ax.text(x0 + tile / 2, y_tiles - 0.05, f"{k_own} of 3", fontsize=7.5, ha="center", va="top",
                            color="#333333")
        x_div = x_blocks["A"] + block_w + cat_gap / 2
        ax.plot([x_div, x_div], [y_tiles - 0.02, y_head], color="#9A9A9A", lw=0.7)
        ax.text(0.05, top - 0.22, row["name"], fontsize=9.5, ha="left", va="top")
    save(fig, "fig_structures")


# ------------------------------------------------------------------ Figures 2-4
def kaplan_meier(time, event):
    """Kaplan-Meier survivor function as (time, survival) step points."""
    time, event = np.asarray(time, float), np.asarray(event, int)
    t_out, s_out, s = [0.0], [1.0], 1.0
    for t in np.unique(time[event == 1]):
        s *= 1 - np.sum((time == t) & (event == 1)) / np.sum(time >= t)
        t_out.append(t)
        s_out.append(s)
    t_out.append(float(time.max()))
    s_out.append(s)
    return np.array(t_out), np.array(s_out)


def hist_bins(limits=HR_LIMITS):
    """Log-HR bins with an edge at HR = 1; the outer edges set the x-limits."""
    lo = np.linspace(np.log(limits[0]), 0, N_BINS // 2 + 1)
    return np.concatenate((lo, np.linspace(0, np.log(limits[1]), N_BINS // 2 + 1)[1:]))


def hist_cell(ax, d, bins, ymax):
    _, edges, patches = ax.hist(d, bins=bins, density=True, edgecolor="white", linewidth=0.2)
    for left, patch in zip(edges[:-1], patches):
        patch.set_facecolor(c.BELOW_COLOR if left < 0.0 else c.ABOVE_COLOR)
    lo, med, hi = np.quantile(d, (0.025, 0.5, 0.975))
    y = -0.12 * ymax
    ax.axvline(0.0, color=c.REF_LINE, linestyle=(0, (3, 2)), linewidth=0.8, zorder=3)
    ax.hlines(y, lo, hi, color=c.INK, linewidth=1.6, zorder=4)
    ax.scatter(med, y, s=10, color=c.INK, edgecolor="white", linewidth=0.3, zorder=5)
    ax.set_xlim(bins[0], bins[-1])
    ax.set_ylim(-0.2 * ymax, 1.05 * ymax)
    ax.set_yticks([])
    ax.spines[["left", "top", "right"]].set_visible(False)
    ax.set_xticks(np.log(HR_TICKS))
    ax.set_xticklabels([f"{t:g}" if t in (0.25, 1.0, 4.0) else "" for t in HR_TICKS], fontsize=7)
    ax.tick_params(axis="x", length=2, pad=1.5, labelbottom=True)


def order_box(name, task, fs, suffix=""):
    """Group name with the target task in bold and the tasks after it in grey."""
    if name == "No prior task":
        parts = [TextArea(name, textprops=dict(fontsize=fs, fontweight="bold"))]
    else:
        tasks, parts = name.split("–"), []
        tgt = tasks.index(task)
        for k, t in enumerate(tasks):
            colour = LATER_GREY if k > tgt else "black"
            if k:
                parts.append(TextArea("–", textprops=dict(fontsize=fs, color=colour)))
            parts.append(TextArea(t, textprops=dict(fontsize=fs, color=colour,
                                                    fontweight="bold" if k == tgt else "normal")))
    if suffix:
        parts.append(TextArea(suffix, textprops=dict(fontsize=fs)))
    return HPacker(children=parts, pad=0, sep=0, align="baseline")


def figure_task(task, data, idata):
    grp = c.groups(task)
    _, draws = c.group_contrasts(idata, task)
    bins = hist_bins()
    ymax = max(np.histogram(d, bins=bins, density=True)[0].max() for d in draws.values())
    n = len(grp)
    with plt.rc_context({"font.size": 10, "axes.labelsize": 10.5, "xtick.labelsize": 9.5,
                         "ytick.labelsize": 9.5, "legend.fontsize": 9}):
        fig = plt.figure(figsize=(c.FULL_WIDTH, 24 * c.CM))
        outer = GridSpec(2, 1, figure=fig, height_ratios=[1.0, 1.75], hspace=0.2, left=0.2, right=0.975,
                         top=0.96, bottom=0.1)
        top = GridSpecFromSubplotSpec(1, 2, subplot_spec=outer[0], width_ratios=[1.6, 1.0], wspace=0.05)
        ax = fig.add_subplot(top[0])
        entries = []
        for name, col, orders in grp:
            sub = data[(data.task == task) & data.order.isin(orders)]
            t, s = kaplan_meier(sub.trials_to_criterion, sub.event)
            ax.step(t, s, where="post", color=col, linewidth=1.5)
            text = order_box(name, task, 8.6, f"  (n = {len(sub)})")
            if name == "No prior task":
                text = VPacker(children=[text, TextArea(" + ".join(c.label(o) for o in orders),
                                                        textprops=dict(fontsize=8.6))], pad=0, sep=3, align="left")
            swatch = DrawingArea(20, 8, 0, 0)
            swatch.add_artist(Line2D([0, 20], [4, 4], color=col, linewidth=1.8))
            entries.append(HPacker(children=[swatch, text], pad=0, sep=6, align="center"))
        ax.set_xlim(0, c.MAX_TRIALS)
        ax.set_ylim(0, 1.02)
        ax.set_xticks([0, 40, 80, 120, 160])
        ax.set_yticks([0, 0.25, 0.5, 0.75, 1.0])
        ax.tick_params(axis="both", length=2.5)
        ax.set_xlabel("Trial Number")
        ax.set_ylabel("Proportion not yet\nat criterion")
        leg_ax = fig.add_subplot(top[1])
        leg_ax.axis("off")
        leg_ax.add_artist(AnnotationBbox(VPacker(children=entries, pad=0, sep=11, align="left"), (0.04, 0.5),
                                         xycoords=leg_ax.transAxes, box_alignment=(0, 0.5), frameon=False))
        # (B) lower triangle: rows are groups 2-5, columns groups 1-4
        gs = GridSpecFromSubplotSpec(n - 1, n - 1, subplot_spec=outer[1], wspace=0.14, hspace=0.42)
        cells = {}
        for i in range(1, n):
            for j in range(i):
                cell = fig.add_subplot(gs[i - 1, j])
                hist_cell(cell, draws[(i, j)], bins, ymax)
                cell.tick_params(axis="x", labelsize=8)
                cells[(i, j)] = cell
        to_pt = fig.dpi_scale_trans
        for i in range(1, n):
            name, col, _ = grp[i]
            cell = cells[(i, 0)]
            cell.add_artist(AnnotationBbox(order_box(name, task, 8.6), (0, 0.5), xycoords=cell.transAxes,
                                           xybox=(-15, 4), boxcoords="offset points", box_alignment=(1, 0.5),
                                           frameon=False, annotation_clip=False))
            cell.add_line(Line2D([0, 0], [0.15, 0.85], transform=cell.transAxes + ScaledTranslation(-8 / 72, 0, to_pt),
                                 color=col, linewidth=2.4, clip_on=False))
        for j in range(n - 1):
            name, col, _ = grp[j]
            cell = cells[(n - 1, j)]
            cell.add_line(Line2D([0.1, 0.9], [0, 0], transform=cell.transAxes + ScaledTranslation(0, -20 / 72, to_pt),
                                 color=col, linewidth=2.4, clip_on=False))
            cell.add_artist(AnnotationBbox(order_box(name, task, 8.6), (0.5, 0), xycoords=cell.transAxes,
                                           xybox=(0, -25), boxcoords="offset points", box_alignment=(0.5, 1),
                                           frameon=False, annotation_clip=False))
        p_top, p_bl, p_br = (cells[k].get_position() for k in ((1, 0), (n - 1, 0), (n - 1, n - 2)))
        fig.text((p_bl.x0 + p_br.x1) / 2, p_bl.y0 - 0.068, "Hazard ratio (log scale)", ha="center", va="top",
                 fontsize=10)
        p_far = cells[(2, 1)].get_position()
        key = [Patch(facecolor=c.ABOVE_COLOR, label="Faster for the order\nnamed on the left"),
               Patch(facecolor=c.BELOW_COLOR, label="Faster for the order\nnamed underneath"),
               Line2D([0], [0], color=c.INK, marker="o", markersize=3.5, linewidth=1.6, label="Median and 95% CrI"),
               Line2D([0], [0], color=c.REF_LINE, linestyle=(0, (3, 2)), linewidth=0.8, label="HR = 1")]
        fig.legend(handles=key, loc="upper left", bbox_to_anchor=(p_far.x1 + 0.06, p_far.y1 + 0.01), frameon=False,
                   handlelength=2.2, fontsize=8.5, labelspacing=0.5)
        tag(fig, ax, "A", dx=-0.075, fontsize=12)
        tag(fig, cells[(1, 0)], "B", dx=-0.075, fontsize=12)
        fig.texts[-1].set_y(p_top.y1 + 0.01)
        save(fig, f"fig_{task}_orders", dpi=200)


# ------------------------------------------------------------------ Figure 5
KINDS = ["1D", "2D-1v3", "2D-bicond", "3D", "guess"]
KIND_NAME = {"1D": "Single feature", "2D-1v3": "Two-feature conjunction", "2D-bicond": "Biconditional",
             "3D": "Majority of three", "guess": "Guessing"}


def figure_strategies():
    table = pd.read_csv(c.RESULTS / "strategy_counts.csv")
    fig, axes = plt.subplots(1, 3, figsize=(c.FULL_WIDTH, 8.4 * c.CM))
    fig.subplots_adjust(left=0.105, right=0.905, bottom=0.33, top=0.93, wspace=0.62)
    im = None
    for ax, task in zip(axes, c.TASKS):
        t = table[table.task == task].set_index("group").loc[[c.label(o) for o in c.ORDERS]]
        counts = t[[f"n_{k}" for k in KINDS]].to_numpy()
        pct = t[[f"pct_{k}" for k in KINDS]].to_numpy()  # largest-remainder rounding; rows sum to 100
        prop = counts / t["n"].to_numpy()[:, None]
        im = ax.imshow(prop, cmap="Greys", vmin=0, vmax=1, aspect="auto")
        for i in range(counts.shape[0]):
            for j in range(counts.shape[1]):
                ax.text(j, i, "1.00" if pct[i, j] == 100 else f".{pct[i, j]:02d}", ha="center", va="center",
                        fontsize=6.5, color="white" if prop[i, j] > 0.5 else "black")
        ax.set_xticks(range(len(KINDS)))
        ax.set_xticklabels([KIND_NAME[k] for k in KINDS], rotation=45, ha="right", rotation_mode="anchor", fontsize=7)
        ax.set_yticks(range(len(c.ORDERS)))
        ax.set_yticklabels([f"{o}\n(n = {n})" for o, n in zip(t.index, t["n"])], fontsize=6.5, linespacing=1.0)
        ax.tick_params(length=0, pad=2)
        ax.set_title(task, fontsize=10)
        for s in ax.spines.values():
            s.set_visible(True)
            s.set_color("#999999")
            s.set_linewidth(0.5)
        ax.set_xticks(np.arange(-0.5, len(KINDS)), minor=True)
        ax.set_yticks(np.arange(-0.5, len(c.ORDERS)), minor=True)
        ax.grid(which="minor", color="white", linewidth=0.8)
        ax.tick_params(which="minor", length=0)
    cax = fig.add_axes([0.925, 0.33, 0.014, 0.60])
    cb = fig.colorbar(im, cax=cax)
    cb.set_label("Proportion of participants", fontsize=8)
    cb.ax.tick_params(labelsize=7, length=2)
    cb.outline.set_linewidth(0.5)
    save(fig, "fig_strategy_heatmap")


def main():
    set_style()
    figure_structures()
    data = c.load_long()
    idata = az.from_netcdf(c.RESULTS / "fits" / "main.nc")
    for task in c.TASKS:
        figure_task(task, data, idata)
    figure_strategies()


if __name__ == "__main__":
    main()
