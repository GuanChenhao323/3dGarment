"""Use the same preselected route for all three fallback policies."""

import argparse
from pathlib import Path

import numpy as np
from check_plan_evidence import render
from choose_edit_preservation import LOCK, SPEC
from compare_vertex_transfer import inputs
from draw_port_stream import checked
from locked_edge_response import ARMS
from paired_program_peers import archive
from predict_stitch_program import digest
from seam_fragments import signature
from summarize_visual_mates import interval

SELECT = "4f9b671bf13dcce2676f62f2c6d1f379029e6f1574a6bf1567e60cd4479af6e2"
SCORES = "54a7cedbe2c4387f55a34527a71234cce7fe2af12decb3e5abd38e65b02e046c"
BASE = ("equal", "ratio", "lookup", "model")
ARMS_EDIT = (*BASE, "adapt_equal", "adapt_lookup", "adapt_model")


def resolve(k, keep):
    return ("ratio" if keep else k[6:]) if k.startswith("adapt_") else k


def join(a, b):
    if a["input"] != b["input"][0]:
        raise ValueError("Different edits")
    result = {}
    for k in ARMS:
        lookup = {t["index"]: t for t in a[k]}
        if len(lookup) != len(a[k]) or len(lookup) != b[k]["conflicts"]:
            raise ValueError("Incomplete choices")
        result[k] = []
        for t in b[k]["trial"]:
            z = lookup[t["index"]]
            if z["keep"] != (min(z["errors"]) <= 3.0) or len(t["edits"]) != 4:
                raise ValueError("Broken routing")
            result[k].append({"keep": z["keep"], **t})
    return result


def totals(rows):
    outcomes = []
    contrasts = []
    for a in ARMS:
        for label in (
            "matched",
            "valid",
            "invalid",
            "keep_valid",
            "keep_invalid",
            "change_valid",
            "change_invalid",
        ):

            def include(t, label=label):
                status = "valid" if t["valid"] else "invalid"
                return label in (
                    "matched",
                    status,
                    ("keep_" if t["keep"] else "change_") + status,
                )

            g = [[t for t in r[a] if include(t)] for r in rows]
            den = np.array([4 * len(x) for x in g])
            rates = {}
            if not den.sum():
                continue
            for k in ARMS_EDIT:
                nested = [
                    [e[resolve(k, t["keep"])] for t in x for e in t["edits"]] for x in g
                ]
                edits = [e for w in nested for e in w]
                counts = np.array([sum(e["success"] for e in w) for w in nested])
                z = rates[k] = counts[den > 0] / den[den > 0]
                outcomes.append(
                    {
                        "arm": a,
                        "group": label,
                        "method": k,
                        "designs": len(z),
                        "edits": len(edits),
                        "keep": sum(t["keep"] for x in g for t in x),
                        "correct_role": sum(t["hit"][k] for x in g for t in x)
                        if k in ("model", "lookup")
                        else -1,
                        "blocked": sum(e["blocked"] for e in edits),
                        "limited_miss": sum(
                            e["limited"] and not e["target"] for e in edits
                        ),
                        "reached_miss": sum(
                            not (e["blocked"] or e["limited"] or e["target"])
                            for e in edits
                        ),
                        **{
                            m: sum(e[m] for e in edits)
                            for m in ("target", "harm", "cut", "success")
                        },
                        "ppm": round(1e6 * float(np.mean(z))),
                    }
                )
            if label in ("matched", "valid", "invalid"):
                for k in ARMS_EDIT[:-1]:
                    delta = rates["adapt_model"] - rates[k]
                    mu, l, h = interval(delta[:, None])[0].tolist()
                    contrasts.append(
                        {
                            "arm": a,
                            "group": label,
                            "control": k,
                            "designs": len(delta),
                            "gains": int((delta > 0).sum()),
                            "losses": int((delta < 0).sum()),
                            "ppm": mu,
                            "lo": l,
                            "hi": h,
                        }
                    )
    return {"preserve_outcomes.csv": outcomes, "preserve_pairs.csv": contrasts}


def decision(t):
    z = {
        (r["arm"], r["method"]): r
        for r in t["preserve_outcomes.csv"]
        if r["group"] == "matched"
    }
    model = z["program", "adapt_model"]
    return (
        all(model["ppm"] > z["program", k]["ppm"] for k in ARMS_EDIT[:-1])
        and model["harm"] <= z["program", "adapt_lookup"]["harm"],
        z["geometry", "adapt_model"]["ppm"] > z["geometry", "adapt_lookup"]["ppm"],
    )


def run(root, first, published):
    src = root / "edit_preserve"
    old = root / "locked_grades"
    s, index = inputs(src, "all", "choose_edit_preservation")
    v, files = inputs(old, "all", "grade_locked_edges")
    if not (
        digest(src / "all/done.json") == SELECT
        and digest(old / "all/done.json") == SCORES
        and s["plan"] == digest(SPEC)
        and s["input"] == v["sources"][0] == LOCK
    ):
        raise ValueError("Archive drift")
    stamp = {
        "code_name": Path(__file__).name,
        "code": digest(Path(__file__)),
        "sources": [SELECT, SCORES],
        "plan": digest(SPEC),
        "helpers": signature(
            (
                "choose_edit_preservation",
                "grade_locked_edges",
                "summarize_visual_mates",
                "paired_program_peers",
            )
        ),
    }

    def one(i, name):
        return {
            "inputs": [index[name], files[name]],
            **join(checked(src, index, i), checked(old, files, i)),
        }

    out = root / "preserve_grades"
    if not published:
        archive(out, stamp, first, one, totals)
    part = "first" if first else "all"
    meta, idx = inputs(out, part, Path(__file__).stem)
    if stamp != meta:
        raise ValueError("Changed score")
    rows = []
    for i in range(1, 9 if first else 501):
        r = checked(out, idx, i)
        if r != {
            "rank": i,
            "source": digest(out / "protocol.json"),
            **one(i, f"case_{i:03d}.json"),
        }:
            raise ValueError("Changed pairing")
        rows.append(r)
    if not first:
        t = totals(rows)
        for k, z in t.items():
            path = out / part / k
            if (
                render(z) != path.read_bytes()
                or published
                and (Path("reports") / k).read_bytes() != path.read_bytes()
            ):
                raise ValueError("Changed report")
            print(k, digest(path))
        print(decision(t))
    print(digest(out / part / "done.json"))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    g = p.add_mutually_exclusive_group()
    for k in ("first", "published"):
        g.add_argument("--" + k, action="store_true")
    run(**vars(p.parse_args()))
