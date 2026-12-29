"""Two bits record whether lookup or the image reader can supply each command."""

from functools import reduce
from operator import and_


def choices(keys, masks, eligible):
    if len(keys) != len(masks) or any(x not in range(4) for x in masks):
        raise ValueError("Invalid reader masks")
    if not masks or not eligible:
        return dict.fromkeys(("mode", "image", "whole", "pair", "edge"), 0)
    joint = reduce(and_, masks)
    panel = {}
    for k, v in zip(keys, masks, strict=True):
        key = tuple(sorted(k))
        panel[key] = panel.get(key, 3) & v
    return {
        "mode": joint & 1,
        "image": joint >> 1,
        "whole": int(bool(joint)),
        "pair": int(all(panel.values())),
        "edge": int(all(masks)),
    }
