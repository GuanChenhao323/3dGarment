"""Check anonymous role decisions on the same generated drawings and match traces."""

import argparse
import json
from pathlib import Path

import numpy as np
from audit_ordered_instructions import annotated, match, rings
from check_plan_evidence import render
from compare_vertex_transfer import inputs
from draw_port_stream import checked
from grade_joint_commands import ALL, interval
from grade_typed_links import SUPPORT
from marginal_draw import seal
from plan_conditional_links import PILOT, private
from predict_free_panel_roles import NEW, PLAN, READ
from predict_stitch_program import digest
from score_coupled_images import cohort
from score_rule_recovery import expected, score
from score_stitch_program import reference
from seam_fragments import signature
from stitch_topology import structure
from trace_command_transfer import LABELS, SOURCES

from sewable.gen.stitch_program import compact, expand

PRED = (
    "free_panel_read",
    "predict_free_panel_roles",
    "6427846324a21287d4a797de1077b30a036c62082fa6c9d085540c51725740ed",
)
FILES = (*SOURCES[1:], PRED)
ARMS = ("original", "mode", *READ, *NEW)
FIELDS = (
    "sewn",
    "cycle_type",
    "cycle_role",
    "cycle_full",
    "exact_role",
    "exact_full",
    "mapped",
    "mapped_role",
    "mapped_full",
    "pairs",
    "side",
    "three",
    "directed",
    "directed_hits",
)
COMP = ("edge", "shape", "shift", "original", "mode", "near")
REPORT = (
    "cycle_role",
    "cycle_full",
    "mapped_role",
    "mapped_full",
    "side",
    "three",
    "directed_hits",
)


def evaluate(d, g, pred, old, ref):
    target = expected(*reference(ref))
    gt = annotated(structure(json.loads(ref["geometry_text"])), truth=target)
    goals = [rings(gt, k) for k in (True, False)]
    scores = {}
    cache = {}
    for s in ALL:
        j = pred["runs"][s]
        plan = old["runs"][s]["typed_base"]
        z = pred["results"][str(j)]
        obj = d["drawings"][j]
        rules = {}
        for k in ("original", "mode"):
            e = d["entries"][d["runs"][s][k]]
            if e["draft"] != j:
                raise ValueError("Not paired")
            rules[k] = e["rules"]
        if obj["status"] != "ok":
            if z.get("failed") != obj["status"]:
                raise ValueError("Missing rejection")
            scores[s] = {m: dict.fromkeys(FIELDS, 0) for m in ARMS}
            continue
        raw = obj["geometry"]
        trace = g["proofs"][j]["initial"]["correspondence"]
        data = structure(raw)
        vals = {}
        for k, ops in (rules | z["commands"]).items():
            key = j, compact(ops)
            if key not in cache:
                ann = annotated(data, ops=ops)
                a = match(rings(ann, True), goals[0]) if plan["oriented"] else 0
                b = match(rings(ann, False), goals[1]) if plan["exact"] else 0
                if (
                    bool(a) != bool(plan["oriented"])
                    or bool(b) != bool(plan["exact"])
                    or b > a
                ):
                    raise ValueError("Wrong order")
                report = score(target, raw["stitches"], expand(raw, ops), trace)
                v = report["all"]
                counts = [int(a >= i) for i in (1, 2, 3, 4)] + [
                    int(b >= i) for i in (3, 4)
                ]
                counts.extend(
                    v[t]
                    for t in (
                        "complete",
                        "full_side",
                        "full_rule",
                        "match",
                        "side",
                        "three",
                    )
                )
                counts.extend(
                    sum(report[m][t] for m in ("gather", "ease"))
                    for t in ("match", "three")
                )
                cache[key] = dict(zip(FIELDS, counts, strict=True))
            vals[k] = cache[key]
            if k in rules:
                orig = g["scores"][s][k]
                prefix = "mode_" if k == "mode" else ""
                if (
                    any(
                        vals[k][f] != plan[prefix + t]
                        for f, t in zip(
                            FIELDS[1:6],
                            ("kind", "donor", "full", "exact_donor", "exact_full"),
                            strict=True,
                        )
                    )
                    or vals[k]["mapped_full"] != orig["full_rule"]
                    or vals[k]["three"] != orig["hits"]
                ):
                    raise ValueError("Could not recover archived endpoints")
        if set(vals) != set(ARMS):
            raise ValueError("Missing method")
        scores[s] = vals
    return scores


def tables(rows, first):
    if first:
        return {}
    totals = []
    effects = []
    details = []
    for sub, n in SUPPORT.items():
        group = [r for r in rows if sub == "all" or r[sub]]
        if len(group) != n:
            raise ValueError("Support")
        x = np.array(
            [
                [[[r["scores"][s][k][m] for m in FIELDS] for k in ARMS] for s in ALL]
                for r in group
            ]
        )
        for j, k in enumerate(ARMS):
            for h, s in enumerate(ALL):
                totals.append(
                    {
                        "subset": sub,
                        "n": n,
                        "arm": k,
                        "seed": s,
                        **dict(zip(FIELDS, x[:, h, j].sum(0).tolist(), strict=True)),
                    }
                )
        for k in NEW:
            v = [r["details"][s][k] for r in group for s in ALL if r["details"][s]]
            details.append(
                {
                    "subset": sub,
                    "arm": k,
                    "drafts": len(v),
                    "changed_drafts": sum(bool(a["changed"]) for a in v),
                    "peak": max(a.get("peak", 0) for a in v),
                    **{
                        f: sum(a[f] for a in v)
                        for f in ("errors", "raw_errors", "unseen", "changed")
                    },
                }
            )
        for k in COMP:
            delta = x[:, :, ARMS.index("panel")] - x[:, :, ARMS.index(k)]
            y = delta.mean(1)
            ng, (l, u) = interval(y, [r["group"] for r in group])
            for m in REPORT:
                j = FIELDS.index(m)
                a = delta[:, :, j]
                scale = 1 if j < 9 else 100
                effects.append(
                    {
                        "subset": sub,
                        "n": n,
                        "groups": ng,
                        "baseline": k,
                        "metric": m,
                        "improved_events": int((a > 0).sum()),
                        "worse_events": int((a < 0).sum()),
                        "positive_images": int((y[:, j] > 0).sum()),
                        "negative_images": int((y[:, j] < 0).sum()),
                        "net": int(a.sum()),
                        "effect": round(float(100 * y[:, j].mean() / scale), 6),
                        "lo": round(float(l[j] / scale), 6),
                        "hi": round(float(u[j] / scale), 6),
                    }
                )
    return {
        "freerole_counts.csv": totals,
        "freerole_effects.csv": effects,
        "freerole_choices.csv": details,
    }


def run(root, paired, refs, first, published):
    private(root)
    out = root / "free_panel_scores"
    idx = []
    for k, script, h in FILES:
        src = root / k
        meta, files = inputs(src, "all", script)
        if (
            digest(src / "all/done.json") != h
            or "paired" in meta
            and meta["paired"] != digest(paired / "paired.json")
            or "refs" in meta
            and meta["refs"] != digest(refs)
        ):
            raise ValueError("Changed archives")
        idx.append(files)
    truth = cohort(paired, refs)
    stamp = {
        "code_name": Path(__file__).name,
        "code": digest(Path(__file__)),
        "helpers": signature(
            (
                "grade_joint_commands",
                "marginal_draw",
                "repeat_typed_grade",
                "grade_typed_links",
                "score_rule_recovery",
                "score_stitch_program",
                "score_coupled_images",
                "compare_vertex_transfer",
                "draw_port_stream",
                "audit_ordered_instructions",
                "stitch_topology",
                "predict_free_panel_roles",
                "trace_command_transfer",
            )
        ),
        "sources": [h for _, _, h in FILES],
        "plan": digest(PLAN),
    }
    rows = []
    for i in PILOT if first else range(1, 501):
        keys = [f[f"case_{i:03d}.json"] for f in idx]
        old, d, g, pred = [
            checked(root / k, f, i) for (k, _, _), f in zip(FILES, idx, strict=True)
        ]
        if (
            pred["input"][0] != keys[1]
            or g["input"][0] != keys[1]
            or any(old[k] != g[k] for k in LABELS)
        ):
            raise ValueError("Unpaired cases")
        details = {
            s: pred["results"][str(j)].get("proofs", {})
            for s, j in pred["runs"].items()
        }
        rows.append(
            {
                "rank": i,
                "input": keys,
                **{k: old[k] for k in LABELS},
                "scores": evaluate(d, g, pred, old, truth[i - 1]),
                "details": details,
            }
        )
    part = "first" if first else "all"
    t = tables(rows, first)
    if not published:
        seal(out, stamp, rows, first, t)
    info, files = inputs(out, part, Path(__file__).stem)
    if info != stamp:
        raise ValueError("Changed protocol")
    for r in rows:
        if checked(out, files, r["rank"]) != {
            **r,
            "source": digest(out / "protocol.json"),
        }:
            raise ValueError("Changed case")
    for name, data in t.items():
        f = out / part / name
        if (
            render(data) != f.read_bytes()
            or published
            and render(data) != (Path("reports") / name).read_bytes()
        ):
            raise ValueError("Table drift")
        print(name, digest(f))
    print(digest(out / part / "done.json"))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("paired", type=Path)
    p.add_argument("refs", type=Path)
    opts = p.add_mutually_exclusive_group()
    for k in ("first", "published"):
        opts.add_argument("--" + k, action="store_true")
    run(**vars(p.parse_args()))
