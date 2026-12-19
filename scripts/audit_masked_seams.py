"""Locate role mistakes by pre-execution geometry on sealed 8B predictions."""

import argparse
import json
from pathlib import Path

from audit_request_transfer import solution
from check_plan_evidence import render
from compare_vertex_transfer import inputs
from compare_visible_repairs import pair
from draw_port_stream import checked
from grade_masked_seams import ALL, LOCK
from paired_controls import references
from paired_program_peers import DEVELOPMENT, archive
from predict_stitch_program import digest
from project_continued_roles import candidate
from project_stitch_addresses import ARMS, answers
from score_rule_recovery import agreement, expected
from score_stitch_program import reference
from seam_fragments import signature
from trace_paired_policy_disagreement import LOOK, study
from train_masked_seams import feature_bank, measured

from sewable.check.seamline import seam_line_residual

SPEC = Path("docs/masked-context-diagnosis.md")
METHODS = (*ALL, "threshold")
SUBSETS = (
    "all",
    "passing",
    "failing",
    "complete",
    "incomplete",
    "seam_equal",
    "ease",
    "gather",
)


def by_address(seq):
    d = {pair(*v[1:3]): v for v in seq}
    if len(d) != len(seq):
        raise ValueError("Duplicate operations")
    return d


def trace(text, arm, item, old, proj, j, g, c, truth):
    control = old["results"][arm + "_equal"]
    if "invalid" in item:
        if not (proj["rejected"] and control["generation_rejected"]):
            raise ValueError("Wrong rejection")
        return {"n": 0, "complete": 0, "rejected": 1, "matches": []}
    if arm == "program":
        lookup, model = [
            solution(item, j, k + "_contour") for k in ("procedure", "emitted")
        ]
    else:
        lookup = candidate(item, g)
        model = lookup if c["status"] == "same" else c["update"] or c["before"]
    ops = {
        "lookup": lookup["operations"],
        "model": model["operations"],
        **proj["requests"],
    }
    maps = {k: by_address(v) for k, v in ops.items()}
    if set(maps) != set(ALL):
        raise ValueError("Missing method")
    obj = json.loads(text)
    obj.pop("relations", None)
    bank = feature_bank(obj)
    _, lengths, _, pairs, *_ = bank
    if any(set(d) != {pair(a, b) for a, b, _ in pairs} for d in maps.values()):
        raise ValueError("Missing operations")
    links = old["proof"][arm]["initial"]
    matches = []
    for i, ((a, b, _), cls, link) in enumerate(
        zip(pairs, measured(bank), links, strict=True)
    ):
        if link["stitch"] != i:
            raise ValueError("Changed order")
        if link["source"] == "unmatched":
            continue
        ga, gb = link["gt"]
        kind, donor, v, receiver = truth[pair(ga, gb)]
        if (
            link["source"] != "gt_match"
            or link["type"] != kind
            or donor not in pair(ga, gb)
        ):
            raise ValueError("Changed declaration")
        u, w = (a, b) if donor == tuple(ga) else (b, a)
        passed = seam_line_residual(kind, lengths[u], lengths[w], v) <= 3.0
        hits = {}
        key = pair(a, b)
        for k, d in maps.items():
            t = agreement(kind, v, receiver, d[key], u)
            hits[k] = [t.get(x, 0) for x in ("kind", "side", "three")]
        label = "seam_equal" if not cls else "ease" if cls < 3 else "gather"
        hit = int(label == kind)
        hits["threshold"] = [
            hit,
            int(hit and (not cls or (a, b)[(cls - 1) % 2] == u)),
            -1,
        ]
        matches.append({"idx": i, "kind": kind, "passed": bool(passed), "hits": hits})
    complete = int(0 < len(matches) == len(pairs) == len(truth))
    if (len(matches), complete, len(pairs)) != (
        control["matched"],
        control["complete"],
        control["n_pred"],
    ):
        raise ValueError("Different denominator")
    return {"n": len(pairs), "complete": complete, "rejected": 0, "matches": matches}


def ceilings(group, idx):
    counts = {k: 0 for k in (*ALL, "whole", "stitch")}
    for r in group:
        if not r["complete"]:
            continue
        flags = [t["hits"] for t in r["matches"]]
        for k in ALL:
            counts[k] += all(q[k][idx] for q in flags)
        counts["whole"] += any(
            all(q[k][idx] for q in flags) for k in ("context", "visible")
        )
        counts["stitch"] += all(q["context"][idx] or q["visible"][idx] for q in flags)
    return counts


def subset(tag, r, t):
    if tag in ("complete", "incomplete"):
        return r["complete"] == (tag == "complete")
    if tag in ("passing", "failing"):
        return t["passed"] == (tag == "passing")
    return tag in ("all", t["kind"])


def tables(rows):
    detail, counts = [], []
    for arm in ARMS:
        g = [r[arm] for r in rows]
        n = sum(t["n"] for t in g)
        covered = sum(len(t["matches"]) for t in g)
        for tag in SUBSETS:
            items = [t["hits"] for r in g for t in r["matches"] if subset(tag, r, t)]
            for k in METHODS:
                detail.append(
                    {
                        "drawing": arm,
                        "group": tag,
                        "method": k,
                        "matched": len(items),
                        "kind": sum(d[k][0] for d in items),
                        "side": sum(d[k][1] for d in items),
                        "correct": -1
                        if k == "threshold"
                        else sum(d[k][2] for d in items),
                        "context_gain": sum(d["context"][1] > d[k][1] for d in items),
                        "context_loss": sum(d["context"][1] < d[k][1] for d in items),
                    }
                )
        for i, k in ((1, "role"), (2, "instruction")):
            counts.append(
                {
                    "drawing": arm,
                    "level": k,
                    "n": len(g),
                    "rejected": sum(t["rejected"] for t in g),
                    "complete": sum(t["complete"] for t in g),
                    "targets": sum(t["targets"] for t in rows),
                    "generated": n,
                    "matched": covered,
                    "unmatched": n - covered,
                    **ceilings(g, i),
                }
            )
    return {"seam_context_roles.csv": detail, "seam_context_ceilings.csv": counts}


def run(val, refs, draw, look, root, first, published):
    cases, texts, seal = answers(val.parent / "paired", val, False)
    cohort, primary, df, lf = study(val, refs, draw, look)
    src = root / "masked_seam_draw"
    meta, idx = inputs(src, "all", "project_masked_seams")
    aux = [
        (root / "plans", "project_contour_amounts"),
        (root / "geometry_control", "project_geometry_amounts"),
        (root / "continued_roles", "project_continued_roles"),
    ]
    if not (
        seal == DEVELOPMENT
        and cases == cohort
        and texts["program"] == primary
        and digest(src / "all/done.json") == LOCK
        and [digest(p / "all/done.json") for p, _ in aux] == meta["sources"][1:]
    ):
        raise ValueError("Source changed")
    ai = [inputs(p, "all", k)[1] for p, k in aux]
    stamp = {
        "code": digest(Path(__file__)),
        "code_name": Path(__file__).name,
        "sources": [LOCK, LOOK],
        "refs": digest(refs),
        "plan": digest(SPEC),
        "helpers": {
            **meta["helpers"],
            **signature(
                (
                    "grade_masked_seams",
                    "trace_paired_policy_disagreement",
                    "score_rule_recovery",
                    "paired_controls",
                )
            ),
        },
    }
    targets = references(cases[:8] if first else cases, "val", refs)

    def one(i, name):
        d = checked(draw, df, i)
        prev = checked(look, lf, i)
        proj = checked(src, idx, i)
        if not (
            proj["input"] == [s[name] for s in (df, *ai)] and prev["input"] == df[name]
        ):
            raise ValueError("Input drift")
        j, g, c = [checked(p, ix, i) for (p, _), ix in zip(aux, ai, strict=True)]
        truth = expected(*reference(targets[cases[i - 1]["garment_id"]]))
        result = {"input": [idx[name], lf[name]], "targets": len(truth)}
        for arm in ARMS:
            result[arm] = trace(
                texts[arm][i - 1],
                arm,
                d["drawings"][arm],
                prev,
                proj[arm],
                j,
                g,
                c,
                truth,
            )
        return result

    out = root / "masked_seam_audit"
    if published:
        s, f = inputs(out, "all", Path(__file__).stem)
        if stamp != s:
            raise ValueError("Changed audit")
        rows = []
        for i in range(1, 501):
            r = checked(out, f, i)
            if r != {
                "rank": i,
                "source": digest(out / "protocol.json"),
                **one(i, f"case_{i:03d}.json"),
            }:
                raise ValueError("Changed judgments")
            rows.append(r)
    else:
        rows = archive(out, stamp, first, one, tables)
    if not first:
        for k, z in tables(rows).items():
            path = out / "all" / k
            if (
                render(z) != path.read_bytes()
                or published
                and (Path("reports") / k).read_bytes() != path.read_bytes()
            ):
                raise ValueError("Summary differs")
            print(k, digest(path))
    print(digest(out / ("first" if first else "all") / "done.json"))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("val", "refs", "draw", "look", "root"):
        p.add_argument(k, type=Path)
    m = p.add_mutually_exclusive_group()
    for k in ("first", "published"):
        m.add_argument("--" + k, action="store_true")
    run(**vars(p.parse_args()))
