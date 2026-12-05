"""Transfer donor placement changes to a sleeve and its sewn attachments up to the armhole."""

from copy import deepcopy

import numpy as np

from sewable.core.pattern import load_garmentcode


def mounted_panels(doc, side):
    if side not in ("left", "right"):
        raise ValueError("Expected one sleeve side")
    pattern = load_garmentcode(doc)
    seeds = {f"{side}_sleeve_{half}" for half in ("f", "b")}
    if not seeds <= pattern.panels.keys():
        raise ValueError("Missing requested sleeve")
    graph = {name: set() for name in pattern.panels}
    for stitch in pattern.stitches:
        a, b = stitch.a[0], stitch.b[0]
        graph[a].add(b)
        graph[b].add(a)
    if not any(n.endswith(("ftorso", "btorso")) for seed in seeds for n in graph[seed]):
        raise ValueError("Cannot locate sleeve-to-torso interface")
    opposite = "right" if side == "left" else "left"
    seen = set(seeds)
    todo = list(seeds)
    while todo:
        for name in graph[todo.pop()] - seen:
            if name.endswith(("ftorso", "btorso")) or name.startswith(
                opposite + "_sleeve_"
            ):
                continue
            seen.add(name)
            todo.append(name)
    return seen


def move_mounts(cut, before, after, side):
    sides = (side,) if isinstance(side, str) else tuple(side)
    members = set()
    for requested in sides:
        group = mounted_panels(cut, requested)
        if group != mounted_panels(before, requested) or group != mounted_panels(
            after, requested
        ):
            raise ValueError("Different sleeve attachment graph")
        members.update(group)
    result = deepcopy(cut)
    native = [
        float(v.get("properties", {}).get("units_in_meter", 100))
        for v in (cut, before, after)
    ]
    if native[1] != native[2] or not all(np.isfinite(native)) or min(native) <= 0:
        raise ValueError("Invalid donor units")
    for name in sorted(members):
        a, b = [v["pattern"]["panels"][name] for v in (before, after)]
        if a.get("rotation") != b.get("rotation"):
            raise ValueError("Changing attachment rotation is unsupported")
        t0, t1 = (np.asarray(p["translation"], dtype=float) for p in (a, b))
        if np.array_equal(t0, t1):
            continue
        target = result["pattern"]["panels"][name]
        target["translation"] = (
            np.asarray(target["translation"]) + (t1 - t0) * native[0] / native[1]
        ).tolist()
    return result
