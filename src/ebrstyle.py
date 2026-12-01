"""Text sizes for Experimental Brain Research: figures are printed at most 174 mm (6.85 in) wide, and lettering
should be about 8-12 pt at that size. Each figure is drawn at its own size, so text is scaled by how much the
figure will shrink. Call begin(figure width in inches) before making each figure, and use fs() for explicit sizes."""
import matplotlib as mpl

PRINT_W = 6.3       # a little under the 6.85 in (174 mm) maximum, so text stays >= 8 pt after the saved image is trimmed or padded
_k = [1.0]


def begin(width_in):
    k = width_in / PRINT_W
    _k[0] = k
    mpl.rcParams.update({"font.size": 8.5 * k, "axes.titlesize": 9 * k, "axes.labelsize": 8.5 * k,
                         "xtick.labelsize": 8 * k, "ytick.labelsize": 8 * k,
                         "legend.fontsize": 8 * k, "legend.title_fontsize": 8 * k})


def fs(old):
    """Map a size written for the old layout to a printed size of 8, 9 or 11 pt."""
    final = 8 if old <= 9 else (9 if old <= 11 else 11)
    return final * _k[0]


def panel_labels(fig, axs, letters="abcdefgh", size=11):
    """Bold lowercase panel letters placed just left of everything drawn for each axis (tick labels, y label),
    level with the top of its title, so they never sit on top of a label. Call after the layout is final."""
    fig.canvas.draw()
    r = fig.canvas.get_renderer()
    inv = fig.transFigure.inverted()
    for ax, l in zip(axs, letters):
        bb = ax.get_tightbbox(r)
        x0, y1 = inv.transform((bb.x0, bb.y1))
        fig.text(x0 - 0.01, y1, l, fontsize=fs(size), fontweight="bold", ha="right", va="top")
