"""Replay all-stitch T2 and locate losses without modifying any scoring rule."""

import argparse
from collections import Counter
from pathlib import Path

from audit_closure_anchors import subset
from compare_vertex_transfer import inputs
from compare_visible_repairs import pair
from cross_closure_rules import NAMES, drawings
from direct_gather_mode import finish
from draw_port_stream import checked
from free_boundary_lengths import restore
from predict_stitch_program import digest, record_json
from replay_t2_sources import verify
from score_stitch_program import parse_output
from seam_fragments import signature

from sewable.gen.stitch_program import compact

ROOTS = (*NAMES, "cross_closure_rules", "grade_closure_rules")
ARMS = ("ee", "es", "se", "ss", "ed", "sd")
PAIRS = (("es", "ee"), ("ss", "se"), ("ss", "ee"), ("ed", "es"), ("sd", "ss"))
KINDS = ("unmatched", "seam_equal", "ease", "modal", "nonmodal")
STATES = ("rejected", "no_match", "pass", "default", "reference", "both")


def classify(matched, failures):
    if not matched:
        return "no_match"
    default = bool(failures["unmatched"])
    reference = sum(failures.values()) > failures["unmatched"]
    return ("pass", "default", "reference", "both")[int(default) + 2 * int(reference)]


def replay(d, s, x, g):
    a = drawings(d, s)
    result = {}
    for name, entry in a.items():
        c = name[0]
        base = entry["drawing"]
        if base["status"] != "ok":
            for t in "esd":
                if not g["scores"][c + t]["generation_rejected"]:
                    raise ValueError("Missing output")
                result[c + t] = {"state": "rejected", "failed": []}
            continue
        p = parse_output(compact(base["geometry"]), "geometry")[0]
        keys = [pair(st.a, st.b) for st in p.stitches]
        proof = g["proof"][name]
        ops = proof["initial"]["ops"]
        kind = {pair(*op[1:3]): subset(op) for op in ops}
        links = proof["initial"]["correspondence"]
        flags = [int(bool(v)) for v in a["separate"]["rules"]]
        if len(keys) != len(flags) or any(
            (k in kind) != (link["source"] == "gt_match") or link["stitch"] != i
            for i, (k, link) in enumerate(zip(keys, links, strict=True))
        ):
            raise ValueError("Inconsistent mapping")
        cache = {}
        for t, sol in (
            (c, entry["solution"]),
            ("s" if c == "e" else "e", x["cross"][name]),
            ("d", proof["diagnostic"]["solution"]),
        ):
            m = c + t
            r = g["scores"][m]
            if sol["status"] != "ok" or not r["valid"] or r["matched"] != len(ops):
                raise ValueError("Changed grading")
            token = compact(sol)
            if token not in cache:
                q = restore(p, **sol["step"])
                ok, passed, cut, _ = verify(q, ops)
                failed = [
                    [i, kind.get(k, "unmatched"), flags[i]]
                    for i, k in enumerate(keys)
                    if k not in passed
                ]
                state = classify(len(ops), Counter(row[1] for row in failed))
                if (state == "pass") != bool(ok and ops):
                    raise ValueError("Non seam T2 failure")
                cache[token] = ({"state": state, "failed": failed}, cut)
            result[m], cut = cache[token]
            if cut != r["t1_fail"] or int(result[m]["state"] == "pass") != r["t2"]:
                raise ValueError("Replay disagrees")
    return result


def report(rows):
    counts = []
    changes = []
    for tag, seq in (("all", rows), ("unseen", [r for r in rows if r["unseen"]])):
        for m in ARMS:
            stats = Counter(r["detail"][m]["state"] for r in seq)
            counts.append(
                {
                    "support": tag,
                    "method": m,
                    "n": len(seq),
                    **{k: stats[k] for k in STATES},
                }
            )
        for a, b in PAIRS:
            for m, base in ((a, b), (b, a)):
                losses = [
                    r["detail"][m]
                    for r in seq
                    if r["detail"][base]["state"] == "pass"
                    and r["detail"][m]["state"] != "pass"
                ]
                stats = Counter(v["state"] for v in losses)
                for k in KINDS:
                    touched = [[f for f in v["failed"] if f[1] == k] for v in losses]
                    changes.append(
                        {
                            "support": tag,
                            "method": m,
                            "base": base,
                            "kind": k,
                            "losses": len(losses),
                            **{t: stats[t] for t in STATES if t != "pass"},
                            "affected": sum(bool(x) for x in touched),
                            "failed": sum(map(len, touched)),
                            "requested_gather": sum(f[2] for x in touched for f in x),
                        }
                    )
    return {"states.csv": counts, "changes.csv": changes}


def run(roots, out, first):
    meta, h = zip(
        *(inputs(d, "all", n) for d, n in zip(roots, ROOTS, strict=True)), strict=True
    )
    hashes = [digest(d / "all/done.json") for d in roots]
    stamps = [digest(d / "protocol.json") for d in roots]
    if (
        not out.resolve().is_relative_to(Path.home().resolve())
        or meta[2]["inputs"] != hashes[:2]
        or [meta[3]["inputs"][j] for j in (0, 1, 3)] != stamps[:3]
    ):
        raise ValueError("Inconsistent inputs")
    out.mkdir(exist_ok=True, parents=True)
    record_json(
        out / "protocol.json",
        {
            "code": digest(Path(__file__)),
            "inputs": hashes,
            "helpers": {
                **meta[3]["helpers"],
                **signature(
                    (
                        *ROOTS,
                        "audit_closure_anchors",
                        "replay_t2_sources",
                        "score_stitch_program",
                        "compare_visible_repairs",
                    )
                ),
            },
        },
    )
    stamp = digest(out / "protocol.json")
    pilot = {} if first else inputs(out, "first", "replay_cross_checks")[1]
    seq = []
    files = {}
    for i in range(1, 9 if first else 501):
        f = f"case_{i:03d}.json"
        hh = [v[f] for v in h]
        d, s, x, g = [checked(p, v, i) for p, v in zip(roots, h, strict=True)]
        if x["input"] != hh[:2] or [g["input"][j] for j in (0, 1, 3)] != hh[:3]:
            raise ValueError("Unpaired input")
        row = {
            "rank": i,
            "source": stamp,
            "input": hh,
            "unseen": g["unseen"],
            "detail": replay(d, s, x, g),
        }
        record_json(out / f, row)
        files[f] = digest(out / f)
        if not first and i <= 8 and files[f] != pilot[f]:
            raise ValueError("Changed pilot")
        seq.append(row)
        if i % 50 == 0:
            print(i, flush=True)
    finish(out, "first" if first else "all", files, report(seq))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("roots", type=Path, nargs=len(ROOTS))
    ap.add_argument("out", type=Path)
    ap.add_argument("--first", action="store_true")
    run(**vars(ap.parse_args()))
