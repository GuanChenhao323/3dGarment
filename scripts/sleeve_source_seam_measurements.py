"""Measure sleeve-to-torso excess on the intact source pattern in millimetres."""

import math

from archived_sleeve_ratio import joins


def features(pat, side=None):
    main = list(joins(pat)[1].values())
    caps = {s[0] for s, _ in main}
    torso = {t[0] for _, t in main}
    all_pairs = [
        (s, t)
        for join in pat.stitches
        for s, t in ((join.a, join.b), (join.b, join.a))
        if s[0] in caps and t[0] in torso
    ]
    if (
        len(caps) != 4
        or not set(main) <= set(all_pairs)
        or any(len({r[j] for r in all_pairs}) != len(all_pairs) for j in (0, 1))
    ):
        raise ValueError("Unsupported segmented correspondence")
    if side is not None:
        if side not in ("left", "right"):
            raise ValueError("Unknown sleeve side")
        main = [(s, t) for s, t in main if s[0].startswith(side + "_")]
        all_pairs = [(s, t) for s, t in all_pairs if s[0].startswith(side + "_")]
        if len(main) != 2:
            raise ValueError("Expected front and back joins on each sleeve")
    for label, rows in [("primary", main), ("full", all_pairs)]:
        lengths = [(pat.edge(s).length(), pat.edge(t).length()) for s, t in rows]
        for step in (0.0, 0.1, 1.0):

            def read_length(x, step=step):
                return math.floor(x / step + 0.5) if step else x

            delta = sum(read_length(s) - read_length(t) for s, t in lengths) / len(main)
            if step:
                delta *= step
            yield {
                "measure": label,
                "round_mm": step,
                "segments": len(rows),
                "mean_excess_mm": delta,
            }


def calibrated_class(pattern, step, side=None):
    # Thresholds frozen on the original 24-design development group.
    threshold = {0.1: 0.05, 1.0: 1.0}[step]
    value = next(
        row["mean_excess_mm"]
        for row in features(pattern, side)
        if row["measure"] == "full" and row["round_mm"] == step
    )
    return value > threshold


def guarded_class(mean_mm, segments):
    """Return a class only if every raw excess consistent with the 0.1 mm readings is on one side."""
    # Four half-panels; two individually rounded lengths per segment.
    # One integer tick here represents 0.025 mm in their average.
    ticks = round(mean_mm * 40)
    if abs(ticks / 40 - mean_mm) > 1e-9:
        raise ValueError("Expected a four-panel sum of 0.1 mm readings")
    if ticks - segments > 2:
        return True
    if ticks + segments <= 2:
        return False
    return None
