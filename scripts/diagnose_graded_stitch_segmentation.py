"""Compare released and authored redrafts without requiring the same edge subdivision."""

import argparse
from collections import defaultdict
from pathlib import Path

import numpy as np
from archived_sleeve_ratio import joins
from bound_pattern_contour_distance import samples
from edit_matched_cap_intents import read
from estimate_cap_fullness_from_surface import native_spec
from localize_sleeve_damage import digest
from prepare_recovered_drapes import record_json
from scipy.spatial import cKDTree
from test_paired_release_grading import comparable
from test_shared_sleeve_reach_families import save

from sewable.core.pattern import load_garmentcode


def groups(pat):
    groups = {
        ("outline", name, ""): list(panel.edges) for name, panel in pat.panels.items()
    }
    stitches = defaultdict(dict)
    for stitch in pat.stitches:
        for (name, idx), (other, _) in ((stitch.a, stitch.b), (stitch.b, stitch.a)):
            stitches["join", name, other][idx] = pat.panels[name].edges[idx]
    groups.update({k: list(v.values()) for k, v in stitches.items()})
    return groups


def difference(a, b):
    def cloud(edges):
        points, radius = zip(*(samples(e, 0.075) for e in edges), strict=True)
        return np.concatenate(points), max(radius)

    p, ep = cloud(a)
    q, eq = cloud(b)
    pq = cKDTree(q).query(p)[0].max()
    qp = cKDTree(p).query(q)[0].max()
    return max(0, pq - eq, qp - ep), max(pq + ep, qp + eq)


def trial(pat, target):
    first, second = groups(pat), groups(target)
    caps = {s[0] for s, _ in joins(target)[1].values()}
    metrics = {}
    for k in (
        ("outline", "sleeve"),
        ("outline", "other"),
        ("join", "sleeve"),
        ("join", "other"),
    ):
        metrics[k] = [0, 0, 0]
    mismatches = 0
    for key in first.keys() | second.keys():
        kind, name, other = key
        # Both sides of joins linked to a sleeve are counted with the sleeve assembly.
        result = metrics[kind, "sleeve" if name in caps or other in caps else "other"]
        if key not in first or key not in second:
            result[2] += 1
            continue
        mismatches += int(len(first[key]) != len(second[key]))
        low, high = difference(first[key], second[key])
        result[0] = max(result[0], low)
        result[1] = max(result[1], high)
    out = {
        "index_matched": int(comparable(pat, target)),
        "redraft_stitches": len(pat.stitches),
        "release_stitches": len(target.stitches),
        "groups_with_different_edge_count": mismatches,
    }
    for (k, scope), (low, high, missing) in metrics.items():
        prefix = k + "_" + scope
        out.update(
            {
                prefix + "_low_mm": low,
                prefix + "_high_mm": high,
                prefix + "_missing": missing,
            }
        )
    return out


def run(a):
    reg = a.paired / "registration.json"
    a.out.mkdir(parents=True, exist_ok=True)
    record_json(
        a.out / "protocol.json",
        {
            "registry": digest(reg),
            "code": digest(Path(__file__)),
            "radius_mm": 0.075,
            "reading": "In the published panel frame, symmetric Hausdorff error for each whole panel boundary and each directed pair of stitched panels. Does not compare stitch order.",
        },
    )
    results = []
    for n, c in enumerate(read(reg)["cases"], 1):
        gid = c["gid"]
        folder = a.dataset.joinpath(*gid.split("__"))
        spec = folder / (folder.name + "_specification.json")
        if (
            digest(spec) != c["spec"]
            or digest(folder / (folder.name + "_design_params.yaml")) != c["design"]
        ):
            raise ValueError("Registered target changed")
        p = load_garmentcode(native_spec(gid, folder, c["truth"]))
        target = load_garmentcode(read(spec))
        results.append(dict(rank=n, **trial(p, target)))
    save(a.out / "scores.csv", results)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("dataset", "paired", "out"):
        p.add_argument(k, type=Path)
    run(p.parse_args())
