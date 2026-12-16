"""Read only released aggregates. Plot the allowance test and matched control."""

from plot_structural_results import INK, LIGHT, ROOT, RUST, SLATE, TEAL, plt, rows


def figure():
    data = {r["method"]: r for r in rows("joint_ease_scores") if r["support"] == "all"}
    execution = {
        r["method"]: r for r in rows("execute_ease_scores") if r["support"] == "all"
    }
    drivers = {
        r["direction"]: r
        for r in rows("joint_ease_drivers")
        if r["control"] == "ease_count"
    }
    arms = [
        ("separate", "Original"),
        ("measured", "Measured lengths"),
        ("histogram", "Class counts matched"),
        ("ease_count", "Ease count matched"),
        ("lookup", "Program lookup"),
        ("categorical", "Program categorical"),
        ("interval", "Program interval"),
    ]
    verified = int(data["interval"]["verified"])
    assert all(
        int(r["verified"]) == verified and r["n"] == "500" for r in data.values()
    )
    assert all(
        execution["attached"][k] == execution["interval"][k]
        for k in ("joint", "verified")
    )
    assert int(data["interval"]["joint"]) - int(data["ease_count"]["joint"]) == int(
        drivers["gain"]["n"]
    ) - int(drivers["loss"]["n"])
    plt.rcParams.update(
        {
            "svg.hashsalt": "joint-ease-fixed",
            "svg.fonttype": "none",
            "font.family": "DejaVu Sans",
        }
    )
    fig, (a, b) = plt.subplots(1, 2, figsize=(12, 4.6))
    fig.subplots_adjust(left=0.18, right=0.97, top=0.68, bottom=0.22, wspace=0.61)
    fig.text(
        0.025,
        0.90,
        "Which sewing instructions did the model recover?",
        size=16,
        weight="bold",
        color=INK,
    )
    fig.text(
        0.025,
        0.825,
        f"500 development images  /  Same final coordinates and gathers  /  {verified} designs pass independent geometry checks",
        size=10,
        color=SLATE,
    )
    for ax in (a, b):
        ax.spines[:].set_visible(False)
        ax.tick_params(length=0, pad=6, labelcolor=SLATE, labelsize=9)
        ax.set_axisbelow(True)
        ax.grid(axis="x", color=LIGHT, lw=0.6)
    a.set_title(
        "A    Joint successes", loc="left", weight="bold", color=INK, size=11, pad=12
    )
    for i, (k, _) in enumerate(arms):
        v = int(data[k]["joint"])
        color = TEAL if i >= 4 else SLATE if i == 0 else RUST
        a.barh(i, verified, height=0.56, color="#EDF3F5")
        a.barh(i, v, height=0.56, color=color)
        a.text(v + 2, i, str(v), va="center", weight="bold", size=9, color=INK)
    a.set_yticks(range(len(arms)), [name for _, name in arms])
    a.set_xticks([0, 25, 50, 75, 100, verified])
    a.set_xlim(0, verified)
    a.set_ylim(len(arms) - 0.5, -0.5)
    b.set_title(
        "B    Interval vs. matched ease count",
        loc="left",
        weight="bold",
        color=INK,
        size=11,
        pad=12,
    )
    b.set_yticks([0, 1, 2], ["Plain only", "Ease only", "Both types"])
    b.set_ylim(2.6, -0.6)
    b.set_xlim(0, 25)
    b.set_xticks([0, 5, 10, 15, 20, 25])
    for direction, dy, color, word in (
        ("gain", -0.15, TEAL, "Gains"),
        ("loss", 0.15, RUST, "Losses"),
    ):
        d = drivers[direction]
        values = [int(d[k]) for k in ("plain", "ease", "both")]
        assert sum(values) == int(d["n"])
        b.barh(
            [i + dy for i in range(3)],
            values,
            height=0.245,
            color=color,
            label=f"{word} ({sum(values)})",
        )
        for i, v in enumerate(values):
            b.text(
                v + 0.45,
                i + dy,
                str(v),
                va="center",
                color=color,
                weight="bold",
                size=9,
            )
    b.legend(loc="lower right", frameon=False, fontsize=9, labelcolor=INK)
    fig.text(
        0.025,
        0.062,
        "Joint success requires verification, all reference instructions and agreement with the emitted program. Panel B counts designs by the error types corrected or introduced.",
        color=SLATE,
        size=8,
    )
    return fig


if __name__ == "__main__":
    fig = figure()
    out = ROOT / "paper/joint_ease.svg"
    fig.savefig(out, metadata={"Date": None})
    out.write_bytes(
        (
            "\n".join(s.rstrip() for s in out.read_text("utf8").splitlines()) + "\n"
        ).encode()
    )
    plt.close(fig)
