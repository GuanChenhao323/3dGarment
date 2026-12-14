"""Read instructions from the same predicted vectors before and after relation closure."""

import argparse
import json
from pathlib import Path

import numpy as np
from compare_visible_repairs import pair
from direct_gather_mode import finish
from draw_port_stream import checked
from free_pair_readout import project
from grade_port_stream import FIELDS, RULES, evaluate
from predict_stitch_program import digest, read, record_json
from read_paired_amounts import proposals
from score_coupled_images import cohort
from score_joint_runs import effect
from score_rule_recovery import expected, score
from score_stitch_program import parse_output, reference
from seam_fragments import signature
from stitch_topology import contour_key, structure
from summarize_visual_mates import interval

from sewable.gen.stitch_program import compact, expand

METHODS = ("measured", "typed", "original")
STAGES = ("free", "closed")
EXTRA = ("n_gt", "correct", "gather", "ease", "full_rule", "joint", "kind", "side")
METRICS = (
    "verified",
    "joint",
    "t2",
    "strict",
    "over",
    "fixed",
    "harmed",
    "correct",
    "gather",
    "ease",
    "full_rule",
    "iou_ppm",
    "f1_ppm",
)
READ = ("learned_gathers", "measured_gathers", "same_donor", "read_hit", "typed_hit")


def readback(free, ops, choices):
    """Reapply both reads to the same original free donor, with no target information."""
    counts = dict.fromkeys(READ, 0)
    for op, guess, typed in zip(
        ops, choices["measured"], choices["typed"], strict=True
    ):
        if not pair(*op[1:3]) == pair(*guess[1:3]) == pair(*typed[1:3]):
            raise ValueError("Different address")
        counts["measured_gathers"] += int(guess[0] == "gather")
        if op[0] != "gather":
            continue
        counts["learned_gathers"] += 1
        length = free.edge(tuple(op[1])).length()

        def hit(x, d=length, ratio=op[3]):
            return int(d * abs(1 / ratio - 1 / x[3]) <= 3)

        counts["typed_hit"] += hit(typed)
        if guess[0] == "gather" and tuple(guess[1]) == tuple(op[1]):
            counts["same_donor"] += 1
            counts["read_hit"] += hit(guess)
    return counts


def assess(d, g, ref):
    e = d["entry"]
    truth = reference(ref)
    labels = expected(*truth)
    target = contour_key(*structure(json.loads(ref["geometry_text"])))
    out = {}
    for stage in STAGES:
        old = "fixed" if stage == "free" else "learned"
        baseline = g["scores"][old]
        if e["status"] != "ok":
            if not baseline["generation_rejected"]:
                raise ValueError("Unrecorded generation failure")
            v = {**baseline, **dict.fromkeys(EXTRA, 0), "n_gt": len(labels)}
            out[stage] = {
                "scores": dict.fromkeys(METHODS, v),
                "readback": dict.fromkeys(READ, 0),
                "proof": {},
            }
            continue
        owner = "free" if stage == "free" else e["owners"]["learned"]
        draft = e["drafts"][owner]
        obj = draft["geometry"]
        if obj["stitches"] != e["drafts"]["free"]["geometry"]["stitches"]:
            raise ValueError("Changed predicted pairs")
        p = parse_output(compact(obj), "geometry")[0]
        if stage == "free":
            free = p
        codes = e["rules"]["learned"]
        ops = sorted(expand(obj, codes), key=lambda t: pair(*t[1:3]))
        if not any(codes):
            ops = [
                ["seam_equal", *k] for k in sorted(pair(s.a, s.b) for s in p.stitches)
            ]
        choices = proposals(p, ops)
        methods = {k: choices[k] for k in METHODS}
        paths = project(methods, p)
        key = "fixed" if stage == "free" else owner
        if compact(paths["original"]) != compact(e["steps"][key]):
            raise ValueError("Changed projection")
        scores, tr = evaluate(
            ref,
            target,
            truth,
            {
                "drawing": draft,
                "solutions": {k: paths[m] for k, m in zip(RULES, METHODS, strict=True)},
            },
            g["signed"],
        )
        if scores[RULES[-1]] != baseline or compact(tr["initial"]) != compact(
            g["proof"][owner]["initial"]
        ):
            raise ValueError("Different archived outcome")
        summary = {}
        for k, m in zip(RULES, METHODS, strict=True):
            conf = score(
                labels, obj["stitches"], methods[m], tr["initial"]["correspondence"]
            )
            a = conf["all"]
            v = scores[k]
            if v["valid"] and v["matched"] != a["match"]:
                raise ValueError("Changed matching")
            summary[m] = dict(
                **v,
                n_gt=len(labels),
                kind=a["kind"],
                side=a["side"],
                correct=a["three"],
                gather=conf["gather"]["three"],
                ease=conf["ease"]["three"],
                full_rule=a["full_rule"],
                joint=v["verified"] * a["full_rule"],
            )
        out[stage] = {
            "scores": summary,
            "readback": readback(free, ops, choices),
            "proof": {
                "paths": paths,
                "requests": methods,
                "trace": tr,
                "rule_names": list(RULES),
            },
        }
    return out


def tables(rows):
    results, pairs, reads = [], [], []
    for stage in STAGES:
        data = [r["results"][stage] for r in rows]
        n = len(data)
        reads.append(
            dict(
                stage=stage,
                n=n,
                **{k: sum(r["readback"][k] for r in data) for k in READ},
            )
        )
        for m in METHODS:
            total = {k: sum(r["scores"][m][k] for r in data) for k in (*FIELDS, *EXTRA)}
            for k in ("iou_ppm", "f1_ppm"):
                total[k] = round(total[k] / n)
            total["cd_um"] = (
                round(total["cd_um"] / total["valid"]) if total["valid"] else ""
            )
            results.append(dict(stage=stage, n=n, method=m, **total))
        for a, b in (
            ("original", "typed"),
            ("original", "measured"),
            ("typed", "measured"),
        ):
            z = np.array(
                [
                    [
                        (r["scores"][a][k] - r["scores"][b][k])
                        / (1e6 if k.endswith("_ppm") else 1)
                        for k in METRICS
                    ]
                    for r in data
                ]
            )
            for k, x, ci in zip(METRICS, z.T, interval(z), strict=True):
                pairs.append(effect(stage, a, b, k, x, ci))
    z = np.array(
        [
            [
                r["results"]["closed"]["readback"][k]
                - r["results"]["free"]["readback"][k]
                for k in READ
            ]
            for r in rows
        ]
    )
    for k, x, ci in zip(READ, z.T, interval(z), strict=True):
        pairs.append(effect("readback", "closed", "free", k, x, ci))
    return {"scores.csv": results, "pairs.csv": pairs, "readback.csv": reads}


def run(paired, refs, draw, grade, out, first):
    roots = (draw, grade)
    meta = [read(p / "protocol.json") for p in roots]
    src = [read(p / "all/done.json") for p in roots]
    hashes = [digest(p / "all/done.json") for p in roots]
    for p, m, s in zip(roots, meta, src, strict=True):
        if m["helpers"] != signature(m["helpers"]) or s["source"] != digest(
            p / "protocol.json"
        ):
            raise ValueError("Stale archive")
    if (
        not out.resolve().is_relative_to(Path.home().resolve())
        or meta[0]["paired"] != digest(paired / "paired.json")
        or meta[1]["refs"] != digest(refs)
        or meta[1]["source"] != hashes[0]
    ):
        raise ValueError("Changed source")
    cases = cohort(paired, refs)
    out.mkdir(exist_ok=True, parents=True)
    record_json(
        out / "protocol.json",
        {
            "code": digest(Path(__file__)),
            "sources": hashes,
            "helpers": signature(
                (
                    "read_paired_amounts",
                    "grade_port_stream",
                    "free_pair_readout",
                    "run_free_boundary",
                    "score_rule_recovery",
                    "compare_visible_repairs",
                    "score_joint_runs",
                    "summarize_visual_mates",
                    "rematch_coupled_images",
                    "score_stitch_program",
                )
            ),
        },
    )
    stamp = digest(out / "protocol.json")
    pilot = None if first else read(out / "first/done.json")
    files = {}
    rows = []
    for i in range(113, 121 if first else 501):
        name = f"case_{i:03d}.json"
        d, g = [
            checked(root, s["files"], i) for root, s in zip(roots, src, strict=True)
        ]
        ref = cases[i - 1]
        if g["input"] != src[0]["files"][name] or g["design"] != ref["design_id"]:
            raise ValueError("Mismatched design")
        if (
            pilot
            and i <= 120
            and (pilot["source"] != stamp or digest(out / name) != pilot["files"][name])
        ):
            raise ValueError("Pilot drift")
        if not (out / name).exists():
            record_json(
                out / name,
                json.loads(
                    compact(
                        {
                            "rank": i,
                            "source": stamp,
                            "design": g["design"],
                            "results": assess(d, g, ref),
                        }
                    )
                ),
            )
        files[name] = digest(out / name)
        r = checked(out, files, i)
        if r["design"] != g["design"]:
            raise ValueError("Different design")
        for v in r["results"].values():
            del v["proof"]
        rows.append(r)
        if i % 10 == 0:
            print(i, flush=True)
    finish(out, "first" if first else "all", files, tables(rows))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    for k in ("paired", "refs", "draw", "grade", "out"):
        ap.add_argument(k, type=Path)
    ap.add_argument("--first", action="store_true")
    run(**vars(ap.parse_args()))
