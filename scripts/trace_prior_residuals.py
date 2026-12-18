"""Split seam residuals on complete prior hits and cross-check the two geometries."""

import argparse
from pathlib import Path

from audit_amount_prior import EXEC
from check_plan_evidence import render
from compare_vertex_transfer import inputs
from compare_visible_repairs import pair
from draw_port_stream import checked
from grade_peer_fields import PREVIOUS
from paired_program_peers import DEVELOPMENT, DRAW, archive, locked
from predict_stitch_program import digest
from project_stitch_addresses import answers
from score_rule_recovery import agreement
from score_stitch_program import parse_output
from seam_fragments import signature

from sewable.check.seamline import seam_line_residual
from sewable.gen.stitch_program import compact

SCORES = "eb28e1c2d876ebdce0d32755e268fc6f0118b21d334663d4b91aefb0f7092ac7"


def split(kind, donor, receiver, pred, truth):
    if kind not in ("gather", "ease"):
        raise ValueError("Expected numeric instruction")
    a = 1 / (pred + int(kind == "ease"))
    b = 1 / (truth + int(kind == "ease"))
    own = donor * a - receiver
    error = donor * (b - a)
    ref = seam_line_residual(kind, donor, receiver, truth)
    check = (
        abs(own + error) if kind == "gather" else max(own + error, receiver - donor, 0)
    )
    if abs(ref - check) > 1e-7:
        raise ValueError("Inconsistent decomposition")
    return {
        "own_signed": own,
        "amount_signed": error,
        "ref": ref,
        "stack": int(ref > 3 and abs(own) <= 3 and abs(error) <= 3 and own * error > 0),
    }


def inspect(p, geometry, ops, req):
    q = p.copy()
    for k, v in q.panels.items():
        v.vertices[:] = geometry[k]
        v.sync_edges()
    failed = []
    own_ok = True
    keys = set()
    for op in ops:
        a, b = op[1:3]
        key = compact(pair(a, b))
        keys.add(key)
        kind, side, value, length = req[key]
        if (
            kind != op[0]
            or not agreement(kind, value, length, op, tuple(side or a))["three"]
        ):
            raise ValueError("Wrong instruction")
        d, r = (q.edge(tuple(x)).length() for x in (a, b))
        pred = op[3] if kind != "seam_equal" else None
        own = seam_line_residual(kind, d, r, pred)
        own_ok &= own <= 3
        if seam_line_residual(kind, d, r, value) > 3:
            extra = (
                split(kind, d, r, pred, value) if kind != "seam_equal" else {"stack": 0}
            )
            failed.append({"kind": kind, "key": key, "own": own, **extra})
    if keys != req.keys() or len(keys) != len(ops):
        raise ValueError("Changed addresses")
    return {"own": int(own_ok), "failed": failed}


def tables(rows):
    if [r["rank"] for r in rows] != list(range(1, 501)):
        raise ValueError("Wrong cohort")
    out = []
    for tag, n in (("full", 71), ("new", 4), ("lost", 2), ("changed_outcome", 6)):
        g = [r for r in rows if tag in r["tags"]]
        if len(g) != n:
            raise ValueError("Wrong group")
        items = [v for r in g for v in r["prior"]["failed"]]
        out.append(
            {
                "support": tag,
                "n": n,
                "own": sum(r["prior"]["own"] for r in g),
                "verified": sum(r["verified"] for r in g),
                "joint": sum(r["joint"] for r in g),
                "original_geometry_joint": sum(r["swap"] for r in g),
                "ref_breach": sum(bool(r["prior"]["failed"]) for r in g),
                "stack_designs": sum(
                    any(v["stack"] for v in r["prior"]["failed"]) for r in g
                ),
                "breaches": len(items),
                "stack": sum(v["stack"] for v in items),
                "ease": sum(v["kind"] == "ease" for v in items),
                "gather": sum(v["kind"] == "gather" for v in items),
                "near_limit": sum(abs(v.get("own_signed", 0)) >= 2.9 for v in items),
                "t2_failure": sum(1 - r["t2"] for r in g),
            }
        )
    return {"prior_residuals.csv": out}


def run(val, draw, root, first, published):
    locked(val / "graded.json", DEVELOPMENT)
    base = root / "prior_exec"
    src = [
        (draw, "project_stitch_addresses", DRAW),
        (base, "execute_amount_prior", EXEC),
        (base / "grade", "audit_amount_prior", SCORES),
        (root / "grade", "grade_program_peers", PREVIOUS),
    ]
    idx = [inputs(p, "all", s) for p, s, h in src]
    if any(digest(p / "all/done.json") != h for p, s, h in src):
        raise ValueError("Drift")
    stamp = {
        "code": digest(Path(__file__)),
        "code_name": Path(__file__).name,
        "sources": [h for p, s, h in src],
        "formula": digest(Path("sewable/check/seamline.py")),
        "helpers": {
            **idx[2][0]["helpers"],
            **signature(
                ("audit_amount_prior", "score_rule_recovery", "score_stitch_program")
            ),
        },
    }
    out = base / "residuals"
    if published:
        prev, f = inputs(out, "all", Path(__file__).stem)
        t = tables([checked(out, f, i) for i in range(1, 501)])
        if prev != stamp or any(
            render(v) != p.read_bytes()
            for k, v in t.items()
            for p in (out / "all" / k, Path("reports") / k)
        ):
            raise ValueError("Changed result")
        print("Verified signed residuals")
        return
    _, texts, _ = answers(val.parent / "paired", val, False)

    def evaluate(i, name):
        sig = [f[name] for a, f in idx]
        d, e, old, labels = [
            checked(p, f, i) for (p, s, h), (a, f) in zip(src, idx, strict=True)
        ]
        if old["input"][::2][:2] != sig[:2] or old["input"][:2] != labels["input"][:2]:
            raise ValueError("Changed inputs")
        a, b = [old["scores"][k] for k in ("emitted", "prior")]
        tags = []
        z = {"input": sig, "tags": tags}
        if not b["full_rule"]:
            return z
        tags.append("full")
        if not a["full_rule"]:
            tags.extend(["new", "changed_outcome"])
        if a["joint"] and not b["joint"]:
            tags.extend(["lost", "changed_outcome"])
        variants = d["drawings"]["program"]["variants"]
        x = variants["emitted"]
        if "owner" in x:
            x = variants[x["owner"]]
        y = e["solutions"].get("prior", x)
        p = parse_output(texts["program"][i - 1], "program")[0]
        prior, swap = [
            inspect(p, w["vertices"], y["operations"], labels["requests"])
            for w in (y, x)
        ]
        if (
            prior["own"] != b["own"]
            or (b["verified"] and prior["failed"])
            or (a["verified"] and swap["failed"])
        ):
            raise ValueError("Different verifier")
        return {
            **z,
            "prior": prior,
            "swap": int(a["verified"] and swap["own"]),
            "original": swap,
            "t2": b["t2"],
            "joint": b["joint"],
            "verified": b["verified"],
        }

    archive(out, stamp, first, evaluate, tables)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("val", "draw", "root"):
        p.add_argument(k, type=Path)
    g = p.add_mutually_exclusive_group()
    g.add_argument("--first", action="store_true")
    g.add_argument("--published", action="store_true")
    run(**vars(p.parse_args()))
