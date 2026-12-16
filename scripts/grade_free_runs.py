"""Independently rematch ordinal-preserving free-run interventions."""

import argparse
import json
import sys
from pathlib import Path

from check_plan_evidence import render
from compare_vertex_transfer import inputs
from cross_free_runs import block
from direct_gather_mode import finish
from draw_port_stream import checked
from grade_curve_assignment import score
from grade_simultaneous import FIELDS
from plan_conditional_links import PILOT, private
from predict_stitch_program import digest, record_json
from score_coupled_images import cohort
from score_rule_recovery import expected
from score_stitch_program import reference
from seam_fragments import signature
from stitch_topology import contour_key, structure
from trace_plan_rules import STAGES
from verify_conditional_links import SELF

from sewable.gen.stitch_program import compact

STUDY = {
    "cross_runs": "cross_free_runs",
    **{k: v for k, v in STAGES.items() if k != "controls"},
    "intent_links": "trace_plan_rules",
    "intent_degrees": "trace_plan_rules",
}
ARMS = ("aa", "ab", "ba", "bb")
CONTRASTS = (("ab", "aa"), ("ba", "bb"), ("bb", "aa"), ("ba", "aa"), ("bb", "ab"))
KEYS = (
    *FIELDS,
    *SELF,
    "full_kind",
    "full_side",
    "full_rule",
    "joint",
    "hits",
    "gather_hits",
)
OUTCOMES = (
    "complete",
    "verified",
    "full_rule",
    "joint",
    "t1_fail",
    "self_pass",
    "iou_ppm",
    "f1_ppm",
)


def changes(a, b):
    result = {"seams": len(a), "kind": 0, "side": 0, "amount": 0}
    for x, y in zip(a, b, strict=True):
        if x == y:
            continue
        if not x or not y:
            result["kind"] += 1
        elif x[0] != y[0] or x[0] != "gather":
            raise ValueError("Unexpected nonzero class")
        elif x[1] != y[1]:
            result["side"] += 1
        else:
            result["amount"] += 1
    return result


def original(d, k):
    mode = "degrees" if k in ("weight", "degree") else "links"
    data = d["garments_degree" if mode == "degrees" else "garments"]["scores"][k]
    intent = d["intent_" + mode]["results"][k]
    if any(data[f] != intent[f] for f in data.keys() & intent.keys()):
        raise ValueError("Archived scores disagree")
    return {f: (data | intent)[f] for f in KEYS}


def grade(d, ref):
    r = d["cross_runs"]
    b = r["variant"]
    versions = {"a": "joint", "b": b}
    rows = {}
    proof = {}
    truth = reference(ref)
    ops = expected(*truth)
    target = contour_key(*structure(json.loads(ref["geometry_text"])))
    instructions = {
        k: block(d, v)["entries"]["separate"]["rules"] for k, v in versions.items()
    }
    for x, y in (("a", "b"), ("b", "a")):
        k = versions[x]
        base = block(d, k)
        rows[x + x] = original(d, k)
        item = r[x + y]
        if item is None:
            if instructions[x] != instructions[y]:
                raise ValueError("Missed intervention")
            rows[x + y] = rows[x + x]
            continue
        if item["rules"] != instructions[y] or instructions[x] == instructions[y]:
            raise ValueError("Wrong treatment")
        top = d["grade_degree" if k in ("weight", "degree") else "topology"]["results"][
            k
        ]
        z, _, p = score(item, base["free"], ref, target, truth, ops, top)
        rows[x + y] = {f: z[f] for f in KEYS}
        proof[x + y] = p["initial"]
    return {
        "scores": rows,
        "proof": proof,
        "changes": changes(instructions["a"], instructions["b"]),
    }


def affected(s, pairs):
    return int(any(s[a][k] != s[b][k] for a, b in pairs for k in ("verified", "joint")))


def tables(rows):
    data = [r for r in rows if r["variant"]]
    n = len(data)
    scores = []
    pairs = []
    for arm in ARMS:
        sums = {k: sum(r["scores"][arm][k] for r in data) for k in KEYS}
        for k in ("iou_ppm", "f1_ppm"):
            sums[k] = round(sums[k] / n)
        scores.append(dict(arm=arm, n=n, **sums))
    for a, b in CONTRASTS:
        for k in OUTCOMES:
            z = [r["scores"][a][k] - r["scores"][b][k] for r in data]
            pairs.append(
                {
                    "arm": a,
                    "control": b,
                    "metric": k,
                    "n": n,
                    "higher": sum(x > 0 for x in z),
                    "lower": sum(x < 0 for x in z),
                    "same": z.count(0),
                    "delta_ppm": round(
                        sum(z) * (1 if k.endswith("_ppm") else 1000000) / n
                    ),
                }
            )
    rules = [r["changes"] for r in data]
    flags = [
        (affected(r["scores"], CONTRASTS[:2]), affected(r["scores"], CONTRASTS[3:]))
        for r in data
    ]
    summary = dict(
        screened=len(rows),
        choices=sum(r["choices"] for r in rows),
        eligible=n,
        changed=sum(bool(r["kind"] + r["side"] + r["amount"]) for r in rules),
        **{k: sum(r[k] for r in rules) for k in rules[0]},
        **{
            k + "_designs": sum(r[k] > 0 for r in rules)
            for k in ("kind", "side", "amount")
        },
        rule_effect=sum(x for x, y in flags),
        drawing_effect=sum(y for x, y in flags),
        both=sum(x * y for x, y in flags),
    )
    return {"scores.csv": scores, "pairs.csv": pairs, "summary.csv": [summary]}


def run(root, paired, refs, first, published):
    private(root)
    out = root / "grade_runs"
    part = "first" if first else "all"
    if published:
        m, f = inputs(out, part, Path(__file__).stem)
        if (
            m["sources"] != {k: digest(root / k / "all/done.json") for k in STUDY}
            or m["refs"] != digest(refs)
            or m["paired"] != digest(paired / "paired.json")
        ):
            raise ValueError("Stale grade")
        rows = [checked(out, f, i) for i in range(1, 501)]
        for k, v in tables(rows).items():
            if (
                not render(v)
                == (out / part / k).read_bytes()
                == Path("reports/free_runs_" + k).read_bytes()
            ):
                raise ValueError("Published " + k)
        print("checked 500 design records and three tables")
        return
    src = {k: inputs(root / k, "all", s) for k, s in STUDY.items()}
    m = src["cross_runs"][0]
    if (
        m["paired"] != digest(paired / "paired.json")
        or m["plan"] != digest(Path("docs/free-runs.md"))
        or any(
            m["sources"][k] != digest(root / k / "all/done.json")
            for k in ("draw", "draw_degree")
        )
    ):
        raise ValueError("Unpaired forecasts")
    truth = cohort(paired, refs)
    for k in ("intent_links", "intent_degrees"):
        meta = src[k][0]
        if (
            meta["refs"] != digest(refs)
            or meta["paired"] != m["paired"]
            or any(
                v != digest(root / j / "all/done.json")
                for j, v in meta["sources"].items()
            )
        ):
            raise ValueError("Unpaired grading")
    protocol = {
        "code": digest(Path(__file__)),
        "helpers": {
            **m["helpers"],
            **src["intent_degrees"][0]["helpers"],
            **signature((*STUDY.values(), "grade_curve_assignment")),
        },
        "paired": m["paired"],
        "refs": digest(refs),
        "sources": {k: digest(root / k / "all/done.json") for k in src},
    }
    old = None if first else inputs(out, "first", Path(__file__).stem)[1]
    rows = []
    for i in PILOT if first else range(1, 501):
        name = f"case_{i:03d}.json"
        sig = {k: f[name] for k, (_, f) in src.items()}
        r = checked(root / "cross_runs", src["cross_runs"][1], i)
        row = {
            "rank": i,
            "variant": r["variant"],
            "choices": r["choices"],
            "input": sig,
        }
        if r["variant"]:
            data = {k: checked(root / k, f, i) for k, (_, f) in src.items()}
            if any(r["input"][k] != sig[k] for k in ("draw", "draw_degree")) or any(
                v != sig[k]
                for j in ("intent_links", "intent_degrees")
                for k, v in data[j]["input"].items()
            ):
                raise ValueError("Case mismatch")
            row.update(grade(data, truth[i - 1]))
        rows.append(row)
    data = tables(rows)
    out.mkdir(exist_ok=True)
    record_json(out / "protocol.json", protocol)
    saved = {}
    h = digest(out / "protocol.json")
    for r in rows:
        i = r["rank"]
        name = f"case_{i:03d}.json"
        row = json.loads(compact(dict(r, source=h)))
        if old and i in PILOT and checked(out, old, i) != row:
            raise ValueError("Pilot drift")
        record_json(out / name, row)
        saved[name] = digest(out / name)
    finish(out, part, saved, data)
    for k in ("summary.csv", "scores.csv"):
        sys.stdout.buffer.write(render(data[k]))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "paired", "refs"):
        p.add_argument(k, type=Path)
    mode = p.add_mutually_exclusive_group()
    mode.add_argument("--first", action="store_true")
    mode.add_argument("--published", action="store_true")
    run(**vars(p.parse_args()))
