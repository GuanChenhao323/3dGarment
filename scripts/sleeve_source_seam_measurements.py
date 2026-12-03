"""Measure sleeve-to-torso excess on the intact source pattern in millimetres."""

import math

from archived_sleeve_ratio import joins


def features(pat):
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
    for label, rows in [("primary", main), ("full", all_pairs)]:
        lengths = [(pat.edge(s).length(), pat.edge(t).length()) for s, t in rows]
        for step in (0.0, 0.1, 1.0):

            def read_length(x, step=step):
                return math.floor(x / step + 0.5) if step else x

            delta = sum(read_length(s) - read_length(t) for s, t in lengths) / 4
            if step:
                delta *= step
            yield {
                "measure": label,
                "round_mm": step,
                "segments": len(rows),
                "mean_excess_mm": delta,
            }


def calibrated_class(pattern, step):
    # Thresholds frozen on the original 24-design development group.
    threshold = {0.1: 0.05, 1.0: 1.0}[step]
    value = next(
        row["mean_excess_mm"]
        for row in features(pattern)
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
