"""Privileged length substitution on frozen matched seams only. Never use for generation."""

import argparse
from pathlib import Path

from compare_vertex_transfer import inputs
from compare_visible_repairs import pair
from condition_rule_amount import MODES, infer, train
from direct_gather_mode import finish
from draw_live_address import selected
from draw_port_stream import checked
from predict_stitch_program import digest, record_json
from score_conditioned_rules import NAMES
from score_coupled_images import cohort
from score_rule_recovery import agreement, expected, materialize
from score_stitch_program import reference
from seam_fragments import signature

from sewable.gen.stitch_program import expand

ORIGINS = ("predicted", "reference")
ARCHIVES = (
    *NAMES,
    "score_conditioned_rules",
    "audit_neighborhood_errors",
    "predict_completed_pairs",
    "draw_panel_vectors",
)


def diagnostic(ref, data, tables, cache):
    *base, scores, diagnosed, pred, vec = data
    old = base[-3]
    if not old["result"]:
        if diagnosed["errors"]:
            raise ValueError("Matched a rejected generation")
        return {"full": False, "matched": []}
    gt, graph = reference(ref)
    truth = expected(gt, graph)
    entries, traces = materialize(*base[:7])
    obj = entries["separate"]["drawing"]["geometry"]
    links = traces["separate"]["correspondence"]
    pre = vec["drafts"]["free"]
    lengths = list(pre["before"])
    for j, r in enumerate(links):
        if r["source"] == "gt_match":
            lengths[j] = [float(gt.edge(tuple(edge)).length()) for edge in r["gt"]]
    query = {**pre, "before": lengths}
    with_answer = infer(tables, cache, selected(pred["plain"]), query, old)
    decisions = {}
    for origin, policies in (
        ("predicted", base[-1]["rules"]),
        ("reference", with_answer),
    ):
        for m in MODES:
            decisions[origin + "_" + m] = expand(obj, policies[m]["program"])
    matched = []
    for err in diagnosed["errors"]:
        j = err["stitch"]
        a, b = links[j]["gt"]
        kind, donor, value, length = truth[pair(a, b)]
        if kind != err["kind"]:
            raise ValueError("Different reference kind")
        direction = tuple(obj["stitches"][j][int(tuple(a) != donor)])
        accept = {
            k: int(agreement(kind, value, length, ops[j], direction).get("three", 0))
            for k, ops in decisions.items()
        }
        matched.append({**err, "pass": accept})
    for m in MODES:
        if (
            sum(r["pass"]["predicted_" + m] for r in matched)
            != scores["scores"][m]["program"]["correct"]
        ):
            raise ValueError("Earlier prediction scores changed")
    return {"full": bool(diagnosed["complete"]), "matched": matched}


def report(rows):
    result = []
    for tag in ("all", "seam_equal", "ease", "gather", "off_median", "wrong_vote"):
        part = [
            [v for v in r["matched"] if tag in ("all", v["kind"], v["reason"])]
            for r in rows
        ]
        for origin in ORIGINS:
            for m in MODES:
                field = origin + "_" + m
                events = [
                    (v["reason"] == "hit", v["pass"][field]) for p in part for v in p
                ]
                result.append(
                    {
                        "support": tag,
                        "input": origin,
                        "mode": m,
                        "n": len(rows),
                        "matched": len(events),
                        "initial": sum(a for a, b in events),
                        "correct": sum(b for a, b in events),
                        "fixed": sum(not a and b for a, b in events),
                        "harmed": sum(a and not b for a, b in events),
                        "full": sum(
                            r["full"] and all(v["pass"][field] for v in r["matched"])
                            for r in rows
                        ),
                    }
                )
    return {"diagnostic.csv": result}


def run(data, paired, refs, roots, out, first):
    meta, locks = zip(
        *(inputs(d, "all", s) for d, s in zip(roots, ARCHIVES, strict=True)),
        strict=True,
    )
    hashes = [digest(p / "all/done.json") for p in roots]
    if (
        not out.resolve().is_relative_to(Path.home().resolve())
        or meta[-4]["inputs"] != hashes[:-4]
        or meta[-4]["refs"] != digest(refs)
        or meta[-5]["training"] != digest(data / "protocol.json")
        or meta[-7]["paired"] != digest(paired / "paired.json")
        or meta[-3]["grade"] != hashes[-6]
        or meta[-5]["inputs"][:2] != hashes[-2:]
    ):
        raise ValueError("Different inputs")
    out.mkdir(exist_ok=True, parents=True)
    record_json(
        out / "protocol.json",
        {
            "code": digest(Path(__file__)),
            "inputs": hashes,
            "privileged": True,
            "helpers": {**meta[-4]["helpers"], **signature(ARCHIVES)},
        },
    )
    stamp = digest(out / "protocol.json")
    pilot = {} if first else inputs(out, "first", "diagnose_ratio_observations")[1]
    tables, _ = train(data)
    cache = {}
    files = {}
    rows = []
    for i, ref in enumerate(cohort(paired, refs)[: 8 if first else 500], 1):
        f = f"case_{i:03d}.json"
        seq = [checked(d, h, i) for d, h in zip(roots, locks, strict=True)]
        hh = [h[f] for h in locks]
        if (
            seq[-4]["input"] != hh[:-4]
            or seq[-3]["input"] != hh[-6]
            or seq[-5]["input"][:2] != hh[-2:]
        ):
            raise ValueError("Crossed cases")
        row = {
            "rank": i,
            "source": stamp,
            "inputs": hh,
            **diagnostic(ref, seq, tables, cache),
        }
        record_json(out / f, row)
        files[f] = digest(out / f)
        if i <= 8 and not first and files[f] != pilot[f]:
            raise ValueError("Pilot changed")
        rows.append(row)
        if i % 50 == 0:
            print(i, flush=True)
    finish(out, "first" if first else "all", files, report(rows))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    for k in ("data", "paired", "refs"):
        ap.add_argument(k, type=Path)
    ap.add_argument("roots", type=Path, nargs=len(ARCHIVES))
    ap.add_argument("out", type=Path)
    ap.add_argument("--first", action="store_true")
    run(**vars(ap.parse_args()))
