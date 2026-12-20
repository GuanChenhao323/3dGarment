"""Project sewn-slot operations on sealed 8B drawings, then grade independently."""

import argparse
import json
from pathlib import Path

import numpy as np
from check_plan_evidence import render
from cluster_plan_rules import cluster
from compare_vertex_transfer import inputs
from compare_visible_repairs import pair
from direct_gather_mode import finish
from draw_port_stream import checked
from fit_stitch_address_table import config
from grade_typed_links import SUPPORT
from paired8_transfer import load_sources, reference
from paired_endpoint import DEVELOPMENT
from paired_program_peers import DRAW
from plan_conditional_links import private
from predict_stitch_program import digest, read, record_json
from project_agreed_values import get
from project_stitch_addresses import ARMS, answers
from score_coupled_images import cohort
from score_rule_recovery import expected, score
from seam_fragments import signature
from solve_rooted_reader import project
from verify_rooted_reader import evaluate

from experiments.structure import evaluate_walk as base
from experiments.structure import paired_walk
from experiments.structure import sewn_addresses as core
from sewable.gen.stitch_program import compact, expand

SPEC = Path("docs/sewn-address-drawings.md")
GROUPS = "dd07cad05d8dc944c61b10641bb46eb1c6140d5fe96510d57500691567531e8e"
KEYS = ("kind", "side", "correct", "matched", "complete")
QUALITY = ("iou_ppm", "f1_ppm")


def read_draft(text, item, arm, banks):
    if "invalid" in item:
        return {"reader": None, "projection": {"use": "rejected"}}
    g = paired_walk.shell(json.loads(text))
    v = core.decisions(g, banks)["votes"]
    g["meta"] = {"n_panels": len(g["panels"]), "n_stitches": len(g["stitches"])}

    def ops(key):
        return sorted(expand(g, v[key]["ops"]), key=lambda r: pair(*r[1:3]))

    if ops("named") != get(item, "procedure")["operations"]:
        raise ValueError("Named command mismatch")
    # The original execution interface calls the tested reader 'root'.
    reader = {"root": {"ops": ops("ordinal")}}
    return {"reader": reader, "projection": project(text, item, reader, arm)}


def execute(val, adr, paired, ids):
    draw = adr / "inputs/generated"
    cases, texts, seal = answers(val.parent / "paired", val, False)
    if seal != DEVELOPMENT or digest(draw / "all/done.json") != DRAW:
        raise ValueError("Wrong drawings")
    _, idx = inputs(draw, "all", "project_stitch_addresses")
    banks, n = core.fit(g for _, _, g in base.rows(paired, "program", 0, 10000))
    if n != 301662:
        raise ValueError("Training drift")
    for i in ids:
        d = checked(draw, idx, i)
        if cases[i - 1]["design_id"] != d["design"]:
            raise ValueError("Design mismatch")
        yield {
            "rank": i,
            "input": idx[f"case_{i:03d}.json"],
            **{
                a: read_draft(texts[a][i - 1], d["drawings"][a], a, banks) for a in ARMS
            },
        }


def assess(i, a, text, d, g, ref, v):
    reader = v["reader"]
    reject = reader is None
    initial = [] if reject else g["proof"][a]["initial"]
    stitches = [] if reject else json.loads(text)["stitches"]
    ops = [] if reject else reader["root"]["ops"]
    rule = score(expected(*ref), stitches, ops, initial)["all"]
    b = g["results"][a + "_procedure"]
    if (
        bool(b["generation_rejected"]) != reject
        or rule["match"] != b["matched"]
        or rule["complete"] != b["complete"]
        or rule["pred"] != b["n_pred"]
    ):
        raise ValueError("Changed initial map")
    z = evaluate(
        i, a, text, d, g, ref, reader, {"root": {"all": rule}}, v["projection"]
    )
    totals = z["scores"]
    for m, rec in totals.items():
        if m == "root":
            rec.update(
                {
                    k: rule[{"correct": "three", "matched": "match"}.get(k, k)]
                    for k in KEYS
                }
            )
        else:
            rec.update({k: g["results"][a + "_" + m][k] for k in KEYS})
    totals["ordinal"] = totals.pop("root")
    totals["named"] = totals.pop("procedure")
    return z


def grade(val, adr, refs, root, paired, pred, ids):
    _, source, _, _, texts, truth = load_sources(val, adr, refs)
    prev = root / "slot_development/grade"
    base.check(prev, "all")
    if digest(prev / "all/done.json") != GROUPS:
        raise ValueError("Unexpected groups")
    groups = read(prev / "all/done.json")["files"]
    old = cohort(paired, refs)
    files = read(pred / "all/done.json")["files"]
    for i in ids:
        d, g, h = source(i)
        r = checked(pred, files, i)
        info = checked(prev, groups, i)
        if r["input"] != h["draw8"] or any(
            old[i - 1][k] != truth[i - 1][k]
            for k in ("design_id", "garment_id", "images")
        ):
            raise ValueError("Unpaired projection")
        target = reference(truth[i - 1])
        yield {
            "rank": i,
            "input": h,
            **{k: info[k] for k in ("group", "unseen", "novel")},
            **{a: assess(i, a, texts[a][i - 1], d, g, target, r[a]) for a in ARMS},
        }


def passes(d, n):
    return (
        min(d["joint"], d["verified"]) > 0
        and d["t1_fail"] <= 0
        and min(d[k] for k in QUALITY) >= -1000 * n
    )


def tables(rows):
    totals = []
    effects = []
    gate = []
    for tag, n in SUPPORT.items():
        sub = [r for r in rows if tag == "all" or r[tag]]
        if len(sub) != n:
            raise ValueError("Missing cohort")
        for a in ARMS:
            items = [r[a]["scores"] for r in sub]
            key = {"support": tag, "arm": a, "n": n}
            for m, v in items[0].items():
                t = {k: sum(z[m][k] for z in items) for k in v}
                for k in QUALITY:
                    t[k] = round(t[k] / n)
                totals.append({**key, "method": m, **t})
            measures = tuple(items[0]["ordinal"])
            diff = np.array(
                [[z["ordinal"][k] - z["named"][k] for k in measures] for z in items],
                dtype=int,
            )
            if a == "geometry" and tag == "all":
                gate.append(
                    {
                        "replace_named": int(
                            passes(dict(zip(measures, diff.sum(0), strict=True)), n)
                        )
                    }
                )
            matrix = diff.astype(float)
            for k in QUALITY:
                matrix[:, measures.index(k)] /= 1e6
            ci = cluster([r["group"] for r in sub], matrix)
            for k, col, b in zip(measures, diff.T, ci, strict=True):
                effects.append(
                    {
                        **key,
                        "metric": k,
                        "higher": int(sum(col > 0)),
                        "lower": int(sum(col < 0)),
                        **{
                            j: b[j] for j in ("groups", "delta_ppm", "lo_ppm", "hi_ppm")
                        },
                    }
                )
    return {
        "slotdraw_counts.csv": totals,
        "slotdraw_pairs.csv": effects,
        "slotdraw_gate.csv": gate,
    }


def run(val, adr, root, paired, stage, refs, first, published):
    private(root)
    if (first and published) or (stage == "grade") != (refs is not None):
        raise ValueError("Invalid stage or reference access")
    study = root / "slot_drawings"
    out = study / stage
    out.mkdir(parents=True, exist_ok=True)
    ids = range(1, 9) if first else range(1, 501)
    part = "first" if first else "all"
    stamp = {
        "code": digest(Path(__file__)),
        "spec": digest(SPEC),
        "draw": DRAW,
        "validation": DEVELOPMENT,
        "engine": [
            digest(Path("sewable", k))
            for k in ("gen/stitch_program.py", "eval/metrics.py", "eval/sewability.py")
        ],
        "fit": config(paired),
        "implementation": [digest(Path(m.__file__)) for m in (base, core, paired_walk)],
        "helpers": signature(
            (
                "audit_ordered_instructions",
                "fit_stitch_address_table",
                "cluster_plan_rules",
                "score_rule_recovery",
                "score_stitch_program",
                "score_coupled_images",
                "project_stitch_addresses",
                "solve_rooted_reader",
                "verify_rooted_reader",
                "paired_program_peers",
                "solve_local_seam_graph",
                "grade_stitch_addresses",
                "rematch_coupled_images",
                "paired8_transfer",
                "project_agreed_values",
            )
        ),
        "other": config(val.parent / "paired")["source"],
    }
    if stamp["other"] != stamp["fit"]["source"]:
        raise ValueError("Different program stream")
    if stage == "execute":
        stream = execute(val, adr, paired, ids)
    else:
        pred = study / "execute"
        base.check(pred, "all")
        if (
            read(pred / "protocol.json") != stamp
            or len(read(pred / "all/done.json")["files"]) != 500
        ):
            raise ValueError("Prediction seal")
        stamp.update(
            pred=digest(pred / "all/done.json"), refs=digest(refs), groups=GROUPS
        )
        stream = grade(val, adr, refs, root, paired, pred, ids)
    if first:
        record_json(out / "protocol.json", stamp)
    else:
        base.check(out, "first")
        if read(out / "protocol.json") != stamp:
            raise ValueError("Protocol drift")
    if published:
        base.check(out, "all")
    source = digest(out / "protocol.json")
    rows = []
    saved = {}
    for j, r in zip(ids, stream, strict=True):
        if j != r["rank"]:
            raise ValueError("Rank mismatch")
        path = out / f"case_{j:03d}.json"
        obj = json.loads(compact({**r, "source": source}))
        if j % 100 == 0:
            print(stage, j, flush=True)
        if published or not first and j in range(1, 9):
            if read(path) != obj:
                raise ValueError("Case drift")
        else:
            record_json(path, obj)
        saved[path.name] = digest(path)
        if stage == "grade":
            rows.append(r)
    extra = tables(rows) if rows and not first else {}
    if not published:
        finish(out, part, saved, extra)
    for k, v in extra.items():
        f = out / part / k
        if (
            render(v) != f.read_bytes()
            or published
            and f.read_bytes() != Path("reports", k).read_bytes()
        ):
            raise ValueError("Summary drift")
        print(k, digest(f))
    print(stage, part, digest(out / part / "done.json"), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("val", "adr", "root", "paired"):
        p.add_argument(key, type=Path)
    p.add_argument("stage", choices=("execute", "grade"))
    p.add_argument("--refs", type=Path)
    p.add_argument("--first", action="store_true")
    p.add_argument("--published", action="store_true")
    run(**vars(p.parse_args()))
