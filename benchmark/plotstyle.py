"""Shared matplotlib style for all EdgeFocus figures (print/IEEE, light surface).

Colours: the first three slots of a CVD-validated categorical palette (they
pass the all-pairs colour-blind check), assigned to entities in a fixed order
so the same path always has the same colour in every figure.
"""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

SERIES = ["#2a78d6", "#1baf7a", "#eb6834", "#eda100", "#e87ba4", "#008300", "#6250d6", "#e34948"]
MODE_COLOR = {"edge": SERIES[0], "cloud-features": SERIES[1], "cloud-frames": SERIES[2]}
MODE_LABEL = {"edge": "Edge (on-device)", "cloud-features": "Cloud · features",
              "cloud-frames": "Cloud · frames"}
PROFILE_LABEL = {"none": "no shaping", "lan": "LAN", "broadband": "Broadband",
                 "lte": "4G/LTE", "constrained": "Constrained"}
TEXT, MUTED, GRID = "#0b0b0b", "#52514e", "#e4e3df"
BLUES = "Blues"


def apply():
    plt.rcParams.update({
        "figure.dpi": 150, "savefig.dpi": 300, "savefig.bbox": "tight",
        "font.family": "DejaVu Sans", "font.size": 8, "axes.titlesize": 9,
        "axes.labelsize": 8, "xtick.labelsize": 7.5, "ytick.labelsize": 7.5,
        "legend.fontsize": 7.5, "legend.frameon": False,
        "axes.edgecolor": MUTED, "axes.labelcolor": TEXT, "xtick.color": MUTED,
        "ytick.color": MUTED, "text.color": TEXT,
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6, "axes.axisbelow": True,
        "lines.linewidth": 2, "lines.markersize": 5,
    })


def save(fig, path):
    fig.savefig(path)
    fig.savefig(str(path).replace(".png", ".pdf"))
    plt.close(fig)
