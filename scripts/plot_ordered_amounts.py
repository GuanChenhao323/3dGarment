"""Illustrate the two reference-assisted interventions over the same frozen plan bank."""

from plot_structural_results import INK, LIGHT, ROOT, RUST, SLATE, TEAL, plt, rows


def figure():
    plt.rcParams.update(
        {
            "svg.hashsalt": "ordered-amounts",
            "svg.fonttype": "none",
            "font.family": "DejaVu Sans",
        }
    )
    f = plt.figure(figsize=(12, 5.2))

    def label(x, y, s, c=INK, size=10, weight="normal"):
        f.text(x, y, s, color=c, size=size, weight=weight, va="center")

    label(
        0.034,
        0.91,
        "Can the generated sewing order support the intended program?",
        size=16.5,
        weight="bold",
    )
    label(
        0.034,
        0.82,
        "Reference-assisted feasibility across twelve generated plans per design. One plan and one correspondence must satisfy every seam.",
        SLATE,
        9.5,
    )
    bank = {
        r["support"]: r for r in rows("orderedamount_scores") if r["method"] == "union"
    }
    scenarios = [
        ("Emitted roles, median", "emitted_median", INK),
        ("Reselect roles only", "bundle_median", RUST),
        ("Adjust amounts only", "emitted_shared", RUST),
        ("Reselect and adjust", "bundle_shared", TEAL),
    ]
    for j, (name, key, color) in enumerate(scenarios):
        label(0.034, 0.552 - j * 0.103, name, color, 10, "bold" if j == 3 else "normal")
    for i, (k, name) in enumerate(
        (
            ("all", "All designs"),
            ("unseen", "Unseen contours"),
            ("novel", "Novel graphs"),
        )
    ):
        d = bank[k]
        x = 0.282 + i * 0.238
        cap = int(d["bundle_structure"])
        label(x, 0.704, name, size=11, weight="bold")
        label(x, 0.644, f"{cap} of {d['n']} match sewing order", SLATE, 8.5)
        ax = f.add_axes([x, 0.191, 0.213, 0.412])
        ax.axis("off")
        ax.set_xlim(0, 1.21 * cap)
        ax.set_ylim(3.5, -0.5)
        for j, (_, key, color) in enumerate(scenarios):
            n = int(d[key])
            ax.barh(j, cap, color=LIGHT, height=0.46)
            ax.barh(j, n, color=color, height=0.46)
            ax.text(
                n + 0.035 * cap,
                j,
                str(n),
                va="center",
                color=color,
                weight="bold",
                size=10,
            )
    label(
        0.034,
        0.119,
        "Bars show distinct designs. The light track ends at the number with compatible cyclic order and sewing flips in each column.",
        SLATE,
        9,
    )
    label(
        0.034,
        0.066,
        "Roles include the operation type and donor. Adjustments share one value across varying stitches in each panel pair. No geometry is tested.",
        SLATE,
        9,
    )
    return f


if __name__ == "__main__":
    f = figure()
    out = ROOT / "paper/ordered_amounts.svg"
    f.savefig(out, metadata={"Date": None})
    out.write_bytes(
        (
            "\n".join(s.rstrip() for s in out.read_text("utf8").splitlines()) + "\n"
        ).encode()
    )
    plt.close(f)
