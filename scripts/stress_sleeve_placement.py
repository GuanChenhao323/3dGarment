"""Challenge only the measured CAD placement, holding flat geometry and both actions fixed."""

import numpy as np

CHALLENGES = (0.0, 0.25, 0.5, 1.0, 2.0, "to_opposite")
METHODS = ("paper", "placement", "guarded", "source_ruler_bit")


def distances(refs, observed):
    return np.sqrt(np.mean(np.sum((refs - observed) ** 2, axis=2), axis=1))


def evaluate(observed, refs, original, actions, geometric, source):
    d = distances(refs, observed)
    start = int(np.argmin(d))
    flag = bool(start)
    if (
        start != round((float(original["fitted_q"]) - 1) * 100)
        or abs(float(original["residual_mm"]) - d[start]) > 1e-7
    ):
        raise ValueError("Placement estimate differs before intervention")
    alternative = 0 if flag else 1 + int(np.argmin(d[1:]))
    v = refs[alternative] - observed
    length = float(d[alternative])

    def state(t):
        e = distances(refs, observed + t * v)
        return bool(np.argmin(e)), abs(float(e[0] - min(e[1:])))

    transition = None
    if length > 0 and state(1.0)[0] != flag:
        lo, hi = 0.0, 1.0
        for _ in range(40):
            t = (lo + hi) / 2
            if state(t)[0] == flag:
                lo = t
            else:
                hi = t
        transition = hi * length
    rows = []
    for level in CHALLENGES:
        radius = length if level == "to_opposite" else level
        moved = min(length, radius)
        after, margin = state(moved / length if length else 0.0)
        ask = margin <= 2 * radius
        for method, choice, bits in (
            ("paper", geometric, 0),
            ("placement", after, 0),
            ("guarded", source if ask else after, int(ask)),
            ("source_ruler_bit", source, 1),
        ):
            r = actions[choice]
            rows.append(
                {
                    "challenge": level,
                    "method": method,
                    "available": 1,
                    "initial_class": int(flag),
                    "selected": int(choice),
                    "ask": bits,
                    "moved_mm": moved,
                    "margin_mm": margin,
                    "first_flip_on_path_mm": transition,
                    "repair": r["repair"],
                    "edit": r["edit"],
                    "joint": r["joint"],
                }
            )
    return rows
