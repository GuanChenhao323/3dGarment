"""Test what a common incoming edition reveals about side and source edition in a native handoff."""

import argparse
import os
import subprocess
import sys
from itertools import combinations
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from edit_matched_cap_intents import read
from localize_sleeve_damage import digest
from prepare_recovered_drapes import record_json
from summarize_mixed_export_edits import read as table
from test_ambiguous_native_handoff import SIDES, ratio, render, score
from test_external_sleeve_mounts import placed_boundary
from test_paired_release_grading import comparable
from test_published_single_gather_edits import atomic_table

from sewable.core.pattern import load_garmentcode


def placed_separation(a, b):
    p, q = [load_garmentcode(v) for v in (a, b)]
    if not comparable(p, q):
        return None
    return max(
        float(
            np.linalg.norm(
                placed_boundary(panel) - placed_boundary(q.panels[k]), axis=1
            ).max()
        )
        for k, panel in p.panels.items()
    )


def assess(a, item, rank, tmp):
    gid = item["gid"]
    folder = a.data.joinpath(*gid.split("__"))
    if digest(folder / (folder.name + "_design_params.yaml")) != item["design"]:
        raise ValueError("Source changed")
    current = render(gid, folder)
    dest = tmp / "older.json"
    subprocess.run(
        [
            sys.executable,
            Path(__file__).with_name("test_ambiguous_native_handoff.py"),
            "render",
            gid,
            folder,
            dest,
        ],
        env={
            **os.environ,
            "PYTHONPATH": str(a.overlay) + os.pathsep + os.environ["PYTHONPATH"],
        },
        check=True,
    )
    older = read(dest)
    if (current["scipy"], older["scipy"]) != ("1.15.3", "1.14.1") or current[
        "numpy"
    ] != older["numpy"]:
        raise ValueError("Wrong programs")
    drafts = (current, older)
    histories = [(v, s) for v in (0, 1) for s in SIDES]
    pairs = set()
    bounds = []
    scores = []
    for (v, s), (w, t) in combinations(histories, 2):
        x = placed_separation(drafts[v][s], drafts[w][t])
        y = placed_separation(drafts[v]["edit_" + s], drafts[w]["edit_" + t])
        conflict = x is None or y is None or max(x, y) > 6
        if conflict:
            pairs.add(frozenset(((v, s), (w, t))))
        bounds.append(
            {
                "rank": rank,
                "first": v,
                "side_a": s,
                "second": w,
                "side_b": t,
                "repair_separation_mm": x,
                "edit_separation_mm": y,
                "topology_conflict": int(x is None or y is None),
                "conflict": int(conflict),
            }
        )
    clique = max(
        n
        for n in range(1, 5)
        if any(
            all(frozenset(p) in pairs for p in combinations(C, 2))
            for C in combinations(histories, n)
        )
    )
    for v, side in histories:
        for w in (0, 1):
            for receipt in ("plain", "both"):
                doc = drafts[w][receipt]
                # Use only versioned templates at the two public damage endpoints when matching receipts.
                lookup = [
                    (i, state)
                    for i in (0, 1)
                    for state in ("plain", "both")
                    if drafts[i][state]["pattern"]["panels"] == doc["pattern"]["panels"]
                ]
                if not lookup:
                    raise ValueError("Receipt outside the two public template editions")
                inferred = lookup[0][0]
                obs = ratio(doc)
                longer = SIDES[int(obs[1] > obs[0])]
                for method, outver, choice in (
                    ("lookup_geometry", inferred, longer),
                    ("lookup_side_bit", inferred, side),
                    ("fixed_side_bit", 0, side),
                    ("side_and_source_bits", v, side),
                ):
                    src = drafts[v]
                    out = drafts[outver]
                    rp, _, r = score(out[choice], src[side])
                    ep, _, e = score(out["edit_" + choice], src["edit_" + side])
                    scores.append(
                        {
                            "rank": rank,
                            "source": v,
                            "receipt_version": w,
                            "receipt": receipt,
                            "side": side,
                            "method": method,
                            "matched_templates": len(lookup),
                            "selected_version": outver,
                            "selected_side": choice,
                            "clique": clique,
                            "repair_flat": rp,
                            "edit_flat": ep,
                            "repair_placed_mm": r,
                            "edit_placed_mm": e,
                            "joint": int(
                                bool(
                                    rp
                                    and ep
                                    and r is not None
                                    and e is not None
                                    and max(r, e) <= 3
                                )
                            ),
                        }
                    )
    return bounds, scores


def run(a):
    a.out.mkdir(exist_ok=True, parents=True)
    plan = a.cohort / "protocol.json"
    record_json(
        a.out / "protocol.json",
        {
            "code": digest(Path(__file__)),
            "cohort": digest(plan),
            "limit": a.limit,
            "input": "exact native received panels at one of two public levels, either edition independent of hidden source; lookup by exact panel content; deterministic first on ties",
            "bound": "four programmed histories; incompatible required stitch topology or maximum separation over the same sampled placed boundary parameters above twice 3 mm; maximum clique lower-bounds message alphabet",
        },
    )
    bounds = []
    rows = []
    for rank, item in enumerate(read(plan)["roster"][: a.limit], 1):
        r = a.out / f"r{rank:03d}.csv"
        b = a.out / f"b{rank:03d}.csv"
        if not r.exists() or not b.exists():
            with TemporaryDirectory(dir=a.out) as tmp:
                bound, score_rows = assess(a, item, rank, Path(tmp))
                atomic_table(b, bound)
                atomic_table(r, score_rows)
        bounds.extend(table(b))
        rows.extend(table(r))
    atomic_table(a.out / "scores.csv", rows)
    atomic_table(a.out / "bounds.csv", bounds)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("data", "cohort", "overlay", "out"):
        p.add_argument(k, type=Path)
    p.add_argument("--limit", type=int)
    run(p.parse_args())
