"""Plot reference-assisted request ceilings and blind selection on the same maps."""

from plot_structural_results import INK, LIGHT, ROOT, RUST, SLATE, TEAL, plt, rows


def counts():
    x = {r["support"]: r for r in rows("signed_amounts")}
    y = {(r["support"], r["arm"]): r for r in rows("bundle_neighbor_signed")}
    result = []
    for k, n in (("exact", 177), ("miss", 49), ("type_fail", 21)):
        a = x[k]
        b = y[k, "joint"]
        c = y[k, "typed"]
        if not (
            int(a["n"]) == int(b["n"]) == int(c["n"]) == n
            and a["typed_median"] == c["program"]
        ):
            raise ValueError("Different cases")
        v = [int(a["any_" + j]) for j in ("median", "quantile", "donor")] + [
            int(c["program"]),
            int(b["program"]),
        ]
        if max(v) > n or min(v) < 0 or max(v[-2:]) > v[2]:
            raise ValueError("Prediction exceeds support")
        result.append((n, v))
    return result


def figure():
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "svg.hashsalt": "signed-support",
            "font.size": 10,
            "text.color": INK,
            "xtick.color": SLATE,
        }
    )
    fig = plt.figure(figsize=(12, 5.3), facecolor="white")
    fig.text(
        0.04,
        0.905,
        "Can the model select the seam instructions its dictionary can express?",
        size=16,
        weight="bold",
    )
    fig.text(
        0.04,
        0.844,
        "Complete programs on a single signed correspondence. Each column narrows the previous subset of 500 development images.",
        color=SLATE,
    )
    fig.text(0.04, 0.727, "Source of instructions", size=11, weight="bold")
    fig.text(0.04, 0.655, "REFERENCE CHOICE", size=9, weight="bold", color=TEAL)
    fig.text(0.04, 0.391, "IMAGE PREDICTION", size=9, weight="bold", color=RUST)
    ys = (0.599, 0.529, 0.459, 0.335, 0.265)
    for y, label in zip(
        ys,
        (
            "Median per position",
            "Up to 15 values per position",
            "One example per bundle",
            "Original Typed model",
            "Joint neighbor selection",
        ),
        strict=True,
    ):
        fig.text(0.04, y, label, va="center")
    for i, ((n, v), title) in enumerate(
        zip(
            counts(),
            ("Exact contours", "Missed by all schedules", "Wrong operation type"),
            strict=True,
        )
    ):
        x = 0.279 + 0.241 * i
        fig.text(x, 0.727, title, size=11, weight="bold")
        fig.text(x, 0.667, f"{n} designs", size=10, color=SLATE)
        ax = fig.add_axes([x, 0.225, 0.207, 0.414])
        ax.set_xlim(0, 124)
        ax.set_ylim(0.225, 0.639)
        for j, (z, y) in enumerate(zip(v, ys, strict=True)):
            pct = z * 100 / n
            color = TEAL if j < 3 else RUST
            ax.barh(y, 100, height=0.032, color=LIGHT)
            ax.barh(y, pct, height=0.032, color=color)
            ax.text(
                105, y, str(z), va="center", fontsize=10, weight="bold", color=color
            )
        ax.axis("off")
    fig.text(
        0.04,
        0.14,
        "Bar length shows the share within each column. Labels count designs. The reference can choose a different compatible type vector for each bundle.",
        size=9,
        color=SLATE,
    )
    fig.text(
        0.04,
        0.084,
        "A training example supplies its full vector of numerical values, with the median also available. These counts precede geometric verification.",
        size=9,
        color=SLATE,
    )
    return fig


if __name__ == "__main__":
    f = figure()
    dest = ROOT / "paper/signed_support.svg"
    f.savefig(dest, metadata={"Date": None})
    data = dest.read_text(encoding="utf8")
    dest.write_bytes(
        ("\n".join(x.rstrip() for x in data.splitlines()) + "\n").encode("utf8")
    )
    plt.close(f)
