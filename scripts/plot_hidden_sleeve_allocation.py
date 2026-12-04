"""Draw an analytic common sleeve with five legal cuff-height limits, in millimetres."""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch


def main():
    arm = 540.0
    denominator = 400.0
    limits = [0.1, 0.15, 0.2, 0.25, 0.3]
    fig, axes = plt.subplots(
        1, 2, figsize=(6.7, 2.65), sharey=True, gridspec_kw={"width_ratios": [1, 2.15]}
    )
    sleeve = "#becad6"
    cuff = "#176d76"
    for ax, p, xlim, title in zip(
        axes,
        (0.1, 1.0),
        (110, 410),
        ("Before editing", "After the same length request"),
        strict=True,
    ):
        for i, fraction in enumerate(limits):
            band = min(0.7 * arm * p, arm * fraction)
            reach = max(50.0, denominator * p - band)
            ax.barh(i, reach, color=sleeve, height=0.56)
            ax.barh(i, band, left=reach, color=cuff, height=0.56)
        ax.set(xlim=(0, xlim), xlabel="Flat length (mm)")
        ax.set_title(title, loc="left", fontsize=10)
        ax.spines[["top", "right", "left"]].set_visible(False)
        ax.tick_params(axis="y", length=0)
        ax.tick_params(labelsize=8)
    axes[0].set_yticks(range(len(limits)), [f"{arm * f:.0f}" for f in limits])
    axes[0].set_ylabel("Cuff limit (mm)")
    axes[0].invert_yaxis()
    fig.legend(
        handles=[
            Patch(color=sleeve, label="Sleeve body"),
            Patch(color=cuff, label="Cuff band"),
        ],
        loc="lower center",
        ncol=2,
        frameon=False,
        fontsize=8,
    )
    fig.subplots_adjust(left=0.1, right=0.98, top=0.87, bottom=0.29, wspace=0.19)
    fig.savefig(
        Path(__file__).resolve().parents[1] / "paper" / "hidden_sleeve_allocation.pdf",
        metadata={"CreationDate": None, "ModDate": None},
    )
    plt.close(fig)


if __name__ == "__main__":
    main()
