"""Factor reporting and execution of numerical requests on all development outputs."""

import argparse
from pathlib import Path

from check_plan_evidence import render
from compare_vertex_transfer import inputs
from draw_port_stream import checked
from grade_program_peers import LOOK
from paired_program_peers import DEVELOPMENT, DRAW, archive, locked
from predict_stitch_program import digest
from project_stitch_addresses import answers
from rematch_coupled_images import changes
from score_stitch_program import parse_output
from seam_fragments import signature
from solve_local_seam_graph import residual
from trace_prior_residuals import EXEC, SCORES

RES = "806f477b3b36200c5a53053be2445fa2cc0d82fea49014df6b1c8800d0644711"
ARMS = ("emitted", "prior")


def combine(geometry, reported, own):
    return {
        "t2": geometry["t2"],
        "verified": geometry["verified"],
        "full_rule": reported["full_rule"],
        "own": int(own),
        "joint": int(own and geometry["verified"] and reported["full_rule"]),
    }


def evaluate_pair(text, item, e, out, diag, old):
    scores = out["scores"]
    reject = scores["emitted"]["generation_rejected"]
    if reject != int("invalid" in item):
        raise ValueError("Changed rejection")
    if not reject:
        variants = item["variants"]
        x = variants["emitted"]
        if "owner" in x:
            x = variants[x["owner"]]
        y = e["solutions"].get("prior", x)
        runs = {"emitted": x, "prior": y}
        q = parse_output(text, "program")[0]
    cells = {}
    for g in ARMS:
        if not reject:
            for k, v in q.panels.items():
                v.vertices[:] = runs[g]["vertices"][k]
                v.sync_edges()
        for m in ARMS:
            own = False
            if not reject:
                ops = runs[m]["operations"]
                own = bool(ops) and all(residual(q, op) <= 3 for op in ops)
            b = combine(scores[g], scores[m], own)
            if g == m and any(scores[g][k] != v for k, v in b.items()):
                raise ValueError("Changed diagonal")
            cells[g + "_" + m] = b
    if cells["emitted_prior"]["joint"] != diag.get("swap", 0):
        raise ValueError("Different swapped outcome")
    attr = {}
    if "changed_outcome" in diag["tags"]:
        links = old["proof"]["program"]["initial"]
        post = out["proofs"]["prior"]
        moved = changes(links, post["correspondence"])
        attr = {
            "over": int(bool(diag["prior"]["failed"])),
            "unstable": int(moved["same_match"] != len(links)),
            "post_bad": int(bool(post["bad"])),
            "fails_t2": 1 - scores["prior"]["t2"],
        }
        if not any(attr.values()) or scores["prior"]["t1_fail"]:
            raise ValueError("Unaccounted failure")
    return {"cells": cells, "tags": diag["tags"], "attr": attr, "reject": reject}


def tables(rows):
    if [r["rank"] for r in rows] != list(range(1, 501)):
        raise ValueError("Wrong cohort")
    out = []
    for g in ARMS:
        for m in ARMS:
            hits = [r["cells"][g + "_" + m] for r in rows]
            delta = [
                b["joint"] - r["cells"]["emitted_emitted"]["joint"]
                for b, r in zip(hits, rows, strict=True)
            ]
            out.append(
                {
                    "geometry": g,
                    "report": m,
                    "n": len(rows),
                    "rejected": sum(r["reject"] for r in rows),
                    **{k: sum(b[k] for b in hits) for k in hits[0]},
                    "gain": delta.count(1),
                    "loss": delta.count(-1),
                }
            )
    if [r["joint"] for r in out[:2] + out[-1:]] != [64, 66, 62]:
        raise ValueError("Failed prior reproduction")
    causes = []
    for tag in ("new", "lost"):
        for over in (0, 1):
            sub = [
                r["attr"]
                for r in rows
                if tag in r["tags"] and r["attr"]["over"] == over
            ]
            causes.append(
                {
                    "support": tag,
                    "over": over,
                    "n": len(sub),
                    **{
                        k: sum(b[k] for b in sub)
                        for k in ("unstable", "post_bad", "fails_t2")
                    },
                }
            )
    if sum(x["n"] for x in causes) != 6:
        raise ValueError("Missing transition")
    return {"prior_cross.csv": out, "prior_outcomes.csv": causes}


def run(val, draw, lookup, root, first, published):
    locked(val / "graded.json", DEVELOPMENT)
    base = root / "prior_exec"
    src = [
        (draw, "project_stitch_addresses", DRAW),
        (base, "execute_amount_prior", EXEC),
        (base / "grade", "audit_amount_prior", SCORES),
        (base / "residuals", "trace_prior_residuals", RES),
        (lookup, "grade_stitch_addresses", LOOK),
    ]
    idx = [inputs(p, "all", s) for p, s, h in src]
    if any(digest(p / "all/done.json") != h for p, s, h in src):
        raise ValueError("Drift")
    stamp = {
        "code": digest(Path(__file__)),
        "code_name": Path(__file__).name,
        "sources": [h for p, s, h in src],
        "helpers": {
            **idx[3][0]["helpers"],
            **signature(
                (
                    "trace_prior_residuals",
                    "rematch_coupled_images",
                    "solve_local_seam_graph",
                )
            ),
        },
    }
    out = base / "cross"
    if published:
        prev, f = inputs(out, "all", Path(__file__).stem)
        t = tables([checked(out, f, i) for i in range(1, 501)])
        if prev != stamp or any(
            render(v) != p.read_bytes()
            for k, v in t.items()
            for p in (out / "all" / k, Path("reports") / k)
        ):
            raise ValueError("Changed result")
        print("Verified crossed execution")
        return
    _, texts, _ = answers(val.parent / "paired", val, False)

    def evaluate(i, name):
        sig = [f[name] for a, f in idx]
        d, e, v, diag, old = [
            checked(p, f, i) for (p, s, h), (a, f) in zip(src, idx, strict=True)
        ]
        if diag["input"][:3] != sig[:3] or v["input"][1] != sig[4]:
            raise ValueError("Different mapping")
        return {
            "input": sig,
            **evaluate_pair(
                texts["program"][i - 1], d["drawings"]["program"], e, v, diag, old
            ),
        }

    archive(out, stamp, first, evaluate, tables)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("val", "draw", "lookup", "root"):
        p.add_argument(k, type=Path)
    g = p.add_mutually_exclusive_group()
    g.add_argument("--first", action="store_true")
    g.add_argument("--published", action="store_true")
    run(**vars(p.parse_args()))
