"""Explain changes in complete correspondence without selecting a proposal."""

import argparse
from collections import Counter
from pathlib import Path

from check_plan_evidence import render
from compare_vertex_transfer import inputs
from draw_port_stream import checked
from grade_interface_drawings import stage
from grade_paired_contour_prior import PRIOR
from marginal_draw import seal
from plan_conditional_links import PILOT, private
from predict_stitch_program import digest, read
from seam_fragments import signature
from train_interface_swaps import FIT

SRC = {
    "ring_grade": "grade_paired_contour_prior",
    "swap_assignment": "audit_interface_gains",
    "swap_plans": "decode_interface_swaps",
}
GRADED = "f281e99a04d95cf554183b372ab304eee44abd94217f98838d17e360b5767f60"


def evaluate(items, sig, keys):
    r, w, p = items
    if any(r["input"][k] != sig[k] for k in ("swap_assignment", "swap_plans")):
        raise ValueError("Assignment drift")
    conflicts = {}
    if "conflict" in r["tags"]:
        if w["reason"] != "panel" or "gain" not in w["tags"]:
            raise ValueError("Wrong conflict")
        picks = p["plans"]["vertical"]["picks"]
        names = [k[0] for k, z in zip(keys, picks, strict=True) if len(k) == 1 and z]
        witness = w["witness"]["mapping"]
        if sorted(witness) != [f"p{i:03d}" for i in range(len(names))]:
            raise ValueError("Wrong ring order")
        targets = [witness[k] for k in sorted(witness)]
        conflicts = {
            "same_names": int(set(names) == set(targets)),
            "same_order": int(names == targets),
        }
    scores = r["scores"]
    return {
        "rank": r["rank"],
        "input": sig,
        "conflicts": conflicts,
        "stages": {k: stage(v) for k, v in scores.items()},
        "complete": {k: v["complete"] for k, v in scores.items()},
    }


def summary(rows):
    if len(rows) != 500:
        raise ValueError("Lost cases")
    selected = [r["conflicts"] for r in rows if r["conflicts"]]
    if len(selected) != 23:
        raise ValueError("Lost conflict group")
    table = []
    for c in ("original", "separate"):
        for kind in ("gain", "loss"):
            a, b = ("paired", c) if kind == "gain" else (c, "paired")
            status = Counter(
                r["stages"][a] for r in rows if r["complete"][a] > r["complete"][b]
            )
            if "incomplete" in status or "invalid" in status:
                raise ValueError("Bad stage")
            table.append(
                {
                    "control": c,
                    "change": kind,
                    "n": sum(status.values()),
                    **{
                        k: status[k]
                        for k in ("length", "unstable_or_cut", "instruction", "success")
                    },
                }
            )
    return {
        "ring_transitions.csv": table,
        "ring_identity.csv": [
            {
                "n": len(selected),
                **{
                    k: sum(v[k] for v in selected) for k in ("same_names", "same_order")
                },
            }
        ],
    }


def run(root, first, published):
    private(root)
    src = {k: inputs(root / k, "all", s) for k, s in SRC.items()}
    hashes = {k: digest(root / k / "all/done.json") for k in src}
    fit = root / "quadrant_fit/all/done.json"
    if not (
        hashes["ring_grade"] == GRADED
        and hashes["swap_assignment"] == PRIOR
        and digest(fit) == FIT
        and hashes["swap_plans"] == src["ring_grade"][0]["sources"]["swap_plans"]
    ):
        raise ValueError("Stale scores")
    stamp = {
        "code": digest(Path(__file__)),
        "code_name": Path(__file__).name,
        "helpers": {
            **src["ring_grade"][0]["helpers"],
            **signature(
                (*SRC.values(), "grade_interface_drawings", "train_interface_swaps")
            ),
        },
        "sources": hashes,
        "fit": FIT,
    }
    keys = read(fit)["keys"]
    out = root / "ring_trace"
    rows = []
    for i in PILOT if first else range(1, 501):
        sig = {k: f[f"case_{i:03d}.json"] for k, (_, f) in src.items()}
        rows.append(
            evaluate([checked(root / k, f, i) for k, (_, f) in src.items()], sig, keys)
        )
    t = {} if first else summary(rows)
    if published:
        old, idx = inputs(out, "all", Path(__file__).stem)
        if (
            old != stamp
            or any(
                checked(out, idx, r["rank"])
                != {**r, "source": digest(out / "protocol.json")}
                for r in rows
            )
            or any(
                render(v) != (out / "all" / k).read_bytes()
                or render(v) != (Path("reports") / k).read_bytes()
                for k, v in t.items()
            )
        ):
            raise ValueError("Changed diagnostic")
        print("Verified match transitions and named correspondences")
        return
    seal(out, stamp, rows, first, t)
    for v in t.values():
        print(render(v).decode())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    g = parser.add_mutually_exclusive_group()
    g.add_argument("--first", action="store_true")
    g.add_argument("--published", action="store_true")
    run(**vars(parser.parse_args()))
