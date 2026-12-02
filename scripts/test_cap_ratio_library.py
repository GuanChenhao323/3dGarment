"""Select and execute sleeve fullness using native or reconstructed candidate drapes."""

import argparse
import csv
import itertools
from functools import lru_cache, partial
from pathlib import Path

import numpy as np
from compare_drape_surfaces import read_surface
from edit_matched_cap_intents import read
from estimate_cap_fullness_from_surface import (
    candidate_fields,
    estimate,
    field,
    registered_spec,
)
from localize_sleeve_damage import digest
from score_cap_local_surfaces import case_geometry
from score_continuous_fullness_edits import editing_functions, grade_tasks
from test_frozen_seam_memory import sha
from test_repeat_invariant_fullness import observations


def nearest(x, prototypes):
    costs = {r: float(np.mean((x - v) ** 2)) for r, v in prototypes.items()}
    best = min(costs.values())
    winners = [r for r in costs if costs[r] == best]
    return winners[0] if len(winners) == 1 else None


def segment_choice(x, knots):
    proposals = {}
    for (start, lo), (end, hi) in itertools.pairwise(knots):
        axis = hi - lo
        norm = axis @ axis
        if norm <= 1e-9:
            return None
        t = float(np.clip((x - lo) @ axis / norm, 0, 1))
        r = end if t == 1 else start + t * (end - start)
        cost = float(np.mean((x - (lo + t * axis)) ** 2))
        proposals[r] = min(cost, proposals.get(r, float("inf")))
    winners = [r for r, value in proposals.items() if value == min(proposals.values())]
    return winners[0] if len(winners) == 1 else None


def midpoint_mesh(a, gid, execute, repeat):
    sid = gid.split("__")[-1]
    folder = a.executable_midpoints / sid
    cut = folder / (sid + "_specification.json")
    registered_spec(cut, execute(1.1)[0])
    outcome = read(folder / str(repeat) / "result.json")
    stamp = {
        "cut": digest(cut),
        "solver": digest(a.config),
        "texture": digest(a.texture),
        "repeat": repeat,
    }
    if outcome["protocol"] != stamp or outcome.get("failure"):
        raise ValueError("Missing or changed executable midpoint")
    return read_surface(Path(outcome["drape"]["final_mesh"]), 10)


def generated_choices(x, lo, mid, hi, frozen):
    if estimate(lo, hi, x) != frozen:
        raise ValueError("Frozen endpoints failed replay")
    ends = {1.0: lo, 1.2: hi}
    three = {**ends, 1.1: mid}
    line = {r: lo + (hi - lo) * t for r, t in ((1.05, 0.25), (1.1, 0.5), (1.15, 0.75))}
    yield "two", nearest(x, ends)
    yield "three", nearest(x, three)
    yield "five_linear", nearest(x, {**ends, **line})
    yield (
        "five_piecewise",
        nearest(x, {**three, 1.05: (lo + mid) / 2, 1.15: (mid + hi) / 2}),
    )
    yield "continuous_linear", frozen["projected"]
    yield "continuous_piecewise", segment_choice(x, [(1.0, lo), (1.1, mid), (1.2, hi)])


def run(a):
    a.fields = a.root / "field_interior_replay"
    original_cases = set(read(a.fields / "protocol.json")["cases"])
    if a.replication:
        a.fields = a.root / "midpoint_replication/fields"
    a.references = a.root / "references"
    a.candidates = a.root / "candidates"
    a.infer_joins = True
    protocol = read(a.fields / "protocol.json")
    if a.replication and original_cases.intersection(protocol["cases"]):
        raise ValueError("Replication roster overlaps the first four garments")
    roster = a.root / "images/summary.json"
    if sha(roster) != protocol["images"] or len(set(protocol["cases"])) != 4:
        raise ValueError("Different interior roster")
    views = read(roster)
    ratios = (1.0, 1.05, 1.10, 1.15, 1.20)
    menus = ((1.0, 1.2), (1.0, 1.1, 1.2), ratios)
    for rank, gid in enumerate(protocol["cases"], 1):
        meshes, points, sites, _, _ = case_geometry(a, gid, views[gid])
        execute, target, _ = editing_functions(a, gid)
        cached = lru_cache(None)(partial(grade_tasks, execute, target))
        observed = list(observations(a, gid, meshes, ratios))
        if len(observed) != 10:
            raise ValueError("Missing observation")
        if a.executable_midpoints:
            frozen = read(a.fields / (gid.split("__")[-1] + ".json"))
            if frozen["id"] != gid:
                raise ValueError("Wrong frozen garment")
        for library, (probes, lo, hi) in candidate_fields(
            meshes, points, sites
        ).items():
            values = {(r, i): field(probes, m) for r, i, m in observed}
            if a.executable_midpoints:
                mid = field(probes, midpoint_mesh(a, gid, execute, library))
            for (truth, i), x in values.items():
                if a.executable_midpoints:
                    key = f"{truth:.2f}/{i}/{library}"
                    choices = generated_choices(
                        x, lo, mid, hi, frozen["predictions"][key]
                    )
                else:
                    choices = [
                        (len(menu), nearest(x, {r: values[r, 1 - i] for r in menu}))
                        for menu in menus
                    ]
                for name, choice in choices:
                    result = cached(choice, truth)
                    yield {
                        "design": rank,
                        "ratio": truth,
                        "observation": i,
                        "probe_library": library,
                        ("method" if a.executable_midpoints else "menu_size"): name,
                        "choice": choice,
                        "repair": int(result.get("repair", {}).get("pass", False)),
                        "edit": int(result.get("edit", {}).get("pass", False)),
                        "joint": int(result["joint"]),
                    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "dataset", "config", "texture", "output"):
        p.add_argument(k, type=Path)
    p.add_argument("--executable-midpoints", type=Path)
    p.add_argument("--replication", action="store_true")
    a = p.parse_args()
    rows = list(run(a))
    if len(rows) != (480 if a.executable_midpoints else 240):
        raise ValueError("Incomplete prototype comparison")
    with a.output.open("x", newline="") as f:
        w = csv.DictWriter(f, rows[0])
        w.writeheader()
        w.writerows(rows)
