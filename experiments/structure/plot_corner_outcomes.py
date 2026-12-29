"""Draw the observed correspondence breakdown and cut intervention from the reports."""

import csv
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
TARGET = ROOT / "paper/corner_outcomes.svg"
INK = "#112f46"
NOTE = "#4a6274"
PASS = "#006e68"
PART = "#dca044"
CUT = "#a93c24"


def scores(name):
    with (ROOT / "reports" / (name + ".csv")).open(encoding="ascii") as f:
        return {
            r["arm"]: {
                k: int(r[k])
                for k in ("strict", "t2", "joint", "t1_fail", "f1_ppm", "verified")
            }
            for r in csv.DictReader(f)
            if r["group"] == "all" and r["stage"] == "final"
        }


def render():
    raw = scores("corner_scores")
    guard = scores("corner_cut_scores")
    out = [
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1050 520" width="1050" height="520" role="img" aria-labelledby="t desc">',
        '<title id="t">How matching and cutting affect the choice of generator</title>',
        '<desc id="desc">T2 counts include incomplete assignments. Checking cuts before the final solve preserves joint counts on these images.</desc>',
        '<rect width="1050" height="520" fill="white"/><g font-family="Arial, Helvetica, sans-serif">',
    ]

    def label(x, y, s, c=INK, sz=16, b=False, align="start"):
        out.append(
            f'<text x="{x}" y="{y}" fill="{c}" font-size="{sz}" font-weight="{700 if b else 400}" text-anchor="{align}">{s}</text>'
        )

    def rect(x, y, w, h, c):
        out.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" fill="{c}"/>')

    label(
        20,
        31,
        "Why T2 and joint success rank the generators differently",
        sz=24,
        b=True,
    )
    label(
        20,
        60,
        "Same predicted layout per image, 500 images. Lookup and Equality change the commands in Coupled.",
        NOTE,
    )
    rect(20, 79, 1010, 1, "#cad5dd")
    label(20, 113, "A   T2 passes by initial assignment", sz=19, b=True)
    label(630, 113, "B   Checking cuts before solving", sz=19, b=True)
    rect(609, 97, 1, 343, "#cad5dd")
    rect(20, 136, 13, 13, PASS)
    label(42, 148, "Complete", NOTE)
    rect(141, 136, 13, 13, PART)
    label(162, 148, "Partial", NOTE)
    label(630, 148, "Original → with fallback", NOTE)
    for x, s in [
        (583, "T2"),
        (661, "Joint"),
        (792, "Cut failures"),
        (942, "Stitch F1"),
    ]:
        label(x, 181, s, NOTE, 15, True, "middle")
    arms = [
        ("free_image", "Free"),
        ("signal_image", "Signal"),
        ("late_image", "Late"),
        ("coupled_image", "Coupled"),
        ("coupled_mode", "Lookup"),
        ("coupled_equal", "Equality"),
    ]
    for j, (arm, name) in enumerate(arms):
        src = raw[arm]
        dst = guard[arm]
        y = 212 + 42 * j
        if arm == "coupled_image":
            rect(12, y - 21, 1026, 36, "#edf6f4")
        label(20, y + 5, name, INK, 16, arm == "coupled_image")
        x = 122
        for v, col, fg in [
            (src["strict"], PASS, "white"),
            (src["t2"] - src["strict"], PART, INK),
        ]:
            w = v * 1.82
            rect(x, y - 13, w, 26, col)
            label(round(x + w / 2, 1), y + 5, v, fg, 15, True, "middle")
            x += w
        label(583, y + 5, src["t2"], INK, 16, True, "middle")
        assert dst["joint"] == src["joint"]
        label(661, y + 5, dst["joint"], PASS, 17, True, "middle")
        for u, key in [(792, "t1_fail"), (942, "f1_ppm")]:

            def fmt(v, metric=key):
                return str(v) if metric == "t1_fail" else f"{v / 1e6:.3f}"

            seq = fmt(src[key])
            if arm != "free_image":
                seq += " → " + fmt(dst[key])
            label(u, y + 5, seq, CUT if key == "t1_fail" else INK, 16, False, "middle")
    rect(20, 455, 1010, 1, "#cad5dd")
    label(
        20,
        481,
        "Joint counts require complete matching, correct commands, successful execution and independent verification.",
        NOTE,
        15,
    )
    label(
        20,
        504,
        "Fallback uses Free coordinates with the same commands when the raw candidate fails cutting. Joint outcomes were unchanged.",
        NOTE,
        15,
    )
    return "\n".join(out + ["</g></svg>", ""])


if __name__ == "__main__":
    TARGET.write_text(render(), encoding="utf8", newline="\n")
