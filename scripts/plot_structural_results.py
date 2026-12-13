"""Generate a two-part comparison from the public paired and inventory tables."""

import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
INK = "#153045"
TEAL = "#007B72"
RUST = "#AE411D"
SLATE = "#516777"
LIGHT = "#DEE8EC"


def rows(file):
    with (ROOT / "reports" / (file + ".csv")).open(encoding="utf8", newline="") as f:
        return list(csv.DictReader(f))


def counts():
    a = [
        r
        for r in rows("structural_closure_pairs")
        if r["support"] == "total"
        and r["method"] == "separate"
        and r["control"] == "separate_fixed"
    ]
    metrics = [
        ("nonmodal_hit", "Gather hits"),
        ("pinned_over", "Seam errors"),
        ("t2", "T2 pass"),
        ("verified", "Verified"),
    ]
    effects = []
    for k, label in metrics:
        (v,) = [r for r in a if r["metric"] == k]
        assert int(v["higher"]) + int(v["lower"]) + int(v["tied"]) == 500
        x, y = int(v["higher"]), int(v["lower"])
        effects.append((label, *((y, x) if k == "pinned_over" else (x, y))))
    groups = []
    for scope in ("exact", "runs"):
        b = [
            r
            for r in rows("structural_support")
            if r["scope"] == scope
            and r["method"] == "separate"
            and r["subset"].startswith("new_")
        ]
        (v,) = [r for r in b if r["subset"] == "new_new"]
        groups.append(
            [
                sum(int(r["designs"]) for r in b),
                int(v["designs"]),
                int(v["recovered"]),
                int(v["recovered_verified"]),
            ]
        )
    return effects, groups


def figure():
    effects, groups = counts()
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 10,
            "text.color": INK,
            "svg.fonttype": "none",
            "svg.hashsalt": "structural-1214",
        }
    )
    fig = plt.figure(figsize=(12.4, 4.65))
    fig.text(
        0.03,
        0.91,
        "Local seam improvements and whole-pattern recovery",
        size=18,
        weight="bold",
    )
    fig.text(
        0.03,
        0.84,
        "500 single-image development inputs   /   Same generated panels and stitch addresses across interventions",
        color=SLATE,
        size=11,
    )
    fig.text(
        0.03,
        0.727,
        "A    Predicted ratios versus a fixed 1.1",
        size=12.5,
        weight="bold",
    )
    fig.text(
        0.518,
        0.727,
        "B    Recovery of structures absent from training",
        size=12.5,
        weight="bold",
    )
    a = fig.add_axes([0.03, 0.155, 0.445, 0.51])
    b = fig.add_axes([0.518, 0.155, 0.452, 0.51])
    for ax in [a, b]:
        ax.set(ylim=(-0.55, 4.2))
        ax.set_axis_off()
        for i in range(4):
            ax.axhline(i - 0.47, color=LIGHT, lw=0.8, zorder=0)
    a.set_xlim(-48, 65)
    a.text(-48, 3.84, "Designs", color=SLATE, weight="bold")
    a.text(-3, 3.84, "Worse", color=RUST, ha="right", weight="bold")
    a.text(3, 3.84, "Better", color=TEAL, weight="bold")
    a.vlines(0, -0.43, 3.53, color=INK, lw=0.9)
    for y, (name, gain, loss) in enumerate(reversed(effects)):
        a.text(-48, y, name, va="center")
        a.barh(y, gain, 0.33, color=TEAL)
        a.barh(y, -loss, 0.33, color=RUST)
        a.text(gain + 1.6, y, str(gain), va="center", weight="bold", color=TEAL)
        a.text(
            -loss - 1.6,
            y,
            str(loss),
            va="center",
            ha="right",
            weight="bold",
            color=RUST,
        )
    b.set_xlim(0, 100)
    b.text(0, 3.84, "Designs remaining", color=SLATE, weight="bold")
    b.text(62, 3.84, "Exact", ha="center", weight="bold", color=TEAL)
    b.text(88, 3.84, "Merged runs", ha="center", weight="bold", color=SLATE)
    for y, name in enumerate(
        [
            "Also verified",
            "Target graph recovered",
            "Output also unseen",
            "Unseen target",
        ]
    ):
        b.text(0, y, name, va="center")
        for x, c, seq in zip([62, 88], [TEAL, SLATE], groups, strict=True):
            b.text(
                x,
                y,
                str(seq[3 - y]),
                ha="center",
                va="center",
                color=c,
                weight="bold",
                size=13,
            )
    fig.text(
        0.03,
        0.075,
        "Donor roles stay fixed. Ties are omitted. Fewer errors count as better.",
        size=9,
        color=SLATE,
    )
    fig.text(
        0.518,
        0.075,
        "Merged runs count consecutive unsewn edges as one. Each column",
        size=9,
        color=SLATE,
    )
    fig.text(
        0.518,
        0.034,
        "uses its own training inventory and the same predicted ratios.",
        size=9,
        color=SLATE,
    )
    return fig


if __name__ == "__main__":
    f = figure()
    dest = ROOT / "paper/structural_results.svg"
    f.savefig(dest, metadata={"Date": None})
    data = dest.read_text(encoding="utf8")
    dest.write_bytes(
        ("\n".join(x.rstrip() for x in data.splitlines()) + "\n").encode("utf8")
    )
    plt.close(f)
