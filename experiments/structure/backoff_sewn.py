"""One training-support decision per drawing before reading archived projection outcomes."""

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
from paired_endpoint import DEVELOPMENT
from paired_program_peers import DRAW
from plan_conditional_links import private
from predict_stitch_program import digest, read, record_json
from project_agreed_values import get
from project_stitch_addresses import ARMS, answers
from seam_fragments import signature

from experiments.structure import evaluate_walk as base
from experiments.structure import paired_walk
from experiments.structure import sewn_addresses as core
from experiments.structure.audit_sewn_drawings import EXEC, GRADE, level
from experiments.structure.augment_sewn import DEV, archive
from experiments.structure.joint_sewn import ARCHIVES, draft, transfer
from sewable.gen.stitch_program import expand

SPEC = Path("docs/sewn-address-backoff.md")
JEXEC = "4e82acd3e3004341be2a8b159b37599544f8a1cffc88014a018337881099b23b"
STREAMS = (*ARMS, "joint")
QUALITY = ("iou_ppm", "f1_ppm")
KEYS = (
    "generation_rejected",
    "no_match",
    "solver_failed",
    "full_rule",
    "t2",
    "verified",
    "joint",
    "t1_fail",
    "harm",
    "repair",
    *QUALITY,
)


def choice(earlier, later, levels):
    changes = [v for a, b, v in zip(earlier, later, levels, strict=True) if a != b]
    return {
        "changed": len(changes),
        "use": "ordinal" if changes and all(x == "sized" for x in changes) else "named",
    }


def select(q, banks):
    g = q["graph"]
    votes = q["votes"]
    levels = [
        level(keys, banks["ordinal"])
        for keys in paired_walk.named_keys(core.ordinal(g)[0])
    ]
    return choice(votes["named"]["ops"], votes["ordinal"]["ops"], levels)


def predict(val, adr, root, paired, ids):
    pred = archive(root, "slot_drawings/execute", EXEC)
    dev = archive(root, "slot_development/predict", DEV)
    joint = archive(root, "slot_joint/execute", JEXEC)
    folder = adr / "inputs/generated"
    _, idx = inputs(folder, "all", "project_stitch_addresses")
    cases, texts, seal = answers(val.parent / "paired", val, False)
    if digest(folder / "all/done.json") != DRAW or seal != DEVELOPMENT:
        raise ValueError("Changed 8B drawings")
    old = archive(root, "draw", ARCHIVES["draw"][1])
    banks, _ = core.fit(g for _, _, g in base.rows(paired, "program", 0, 10000))
    for i in ids:
        d = checked(folder, idx, i)
        r = pred(i)
        if (
            d["design"] != cases[i - 1]["design_id"]
            or r["input"] != idx[f"case_{i:03d}.json"]
        ):
            raise ValueError("Wrong rank")
        row = {"rank": i}
        for a in ARMS:
            item = d["drawings"][a]
            reader = r[a]["reader"]
            if reader is None:
                if "invalid" not in item:
                    raise ValueError("Rejection drift")
                row[a] = choice([], [], [])
                continue
            g = paired_walk.shell(json.loads(texts[a][i - 1]))
            g["meta"] = {"n_panels": len(g["panels"]), "n_stitches": len(g["stitches"])}
            q = core.decisions(g, banks)
            for m, stored in (
                ("named", get(item, "procedure")["operations"]),
                ("ordinal", reader["root"]["ops"]),
            ):
                ops = sorted(
                    expand(g, q["votes"][m]["ops"]), key=lambda op: pair(*op[1:3])
                )
                if stored != ops:
                    raise ValueError("8B code drift")
            row[a] = select(q, banks)
        q = dev(i)["proposals"][0]
        free = draft({"draw": old(i)})
        p = joint(i)["projection"]
        if free["status"] == "ok":
            if (
                core.decisions(q["graph"], banks) != q
                or transfer(q, free["geometry"]) != p["rules"]
            ):
                raise ValueError("Joint code drift")
            row["joint"] = select(q, banks)
        else:
            if p["rejection"] != free["status"]:
                raise ValueError("Joint rejection drift")
            row["joint"] = choice([], [], [])
        yield row


def subset(z):
    out = {}
    for k in KEYS:
        if k in z:
            out[k] = z[k]
        elif k == "no_match":
            out[k] = int(z["valid"] and not z["matched"])
        else:
            out[k] = z[{"harm": "harmed", "repair": "fixed"}[k]]
    return out


def grade(root, pred, ids):
    idx = read(pred / "all/done.json")["files"]
    first = archive(root, "slot_drawings/grade", GRADE)
    second = archive(
        root, "slot_joint/grade", digest(root / "slot_joint/grade/all/done.json")
    )
    for i in ids:
        x = first(i)
        y = second(i)
        r = checked(pred, idx, i)
        if any(x[k] != y[k] for k in ("group", "unseen", "novel")):
            raise ValueError("Unpaired outcomes")
        row = {"rank": i, **{k: x[k] for k in ("group", "unseen", "novel")}}
        for a in STREAMS:
            v = y["scores"] if a == "joint" else x[a]["scores"]
            use = r[a]["use"]
            row[a] = {
                "use": use,
                "complete": v["named"]["complete"],
                "named": subset(v["named"]),
                "selected": subset(v[use]),
            }
        yield row


def passes(d, n):
    return (
        d["joint"] >= 3
        and min(d["verified"], d["t2"]) >= 0
        and max(d["t1_fail"], d["harm"]) <= 0
        and min(d[k] for k in QUALITY) >= -1000 * n
    )


def tables(rows):
    counts = []
    effects = []
    gates = []
    for tag, n in SUPPORT.items():
        sub = [r for r in rows if tag == "all" or r[tag]]
        if len(sub) != n:
            raise ValueError("Wrong denominator")
        for a in STREAMS:
            g = [r[a] for r in sub]
            t = {k: sum(v["selected"][k] for v in g) for k in KEYS}
            for k in QUALITY:
                t[k] = round(t[k] / n)
            counts.append(
                {
                    "support": tag,
                    "arm": a,
                    "n": n,
                    "switch_complete": sum(
                        v["use"] == "ordinal" and v["complete"] for v in g
                    ),
                    "switch_incomplete": sum(
                        v["use"] == "ordinal" and not v["complete"] for v in g
                    ),
                    **t,
                }
            )
            diff = np.array(
                [[v["selected"][k] - v["named"][k] for k in KEYS] for v in g]
            )
            if tag == "all":
                gates.append(
                    {
                        "arm": a,
                        "advance": int(
                            passes(dict(zip(KEYS, diff.sum(0), strict=True)), n)
                        ),
                    }
                )
            scale = np.array([1e-6 if k in QUALITY else 1 for k in KEYS])
            ci = cluster([v["group"] for v in sub], diff * scale)
            for k, col, b in zip(KEYS, diff.T, ci, strict=True):
                effects.append(
                    {
                        "support": tag,
                        "arm": a,
                        "metric": k,
                        "higher": int(sum(col > 0)),
                        "lower": int(sum(col < 0)),
                        **{
                            j: b[j] for j in ("groups", "delta_ppm", "lo_ppm", "hi_ppm")
                        },
                    }
                )
    return {
        "slotguard_counts.csv": counts,
        "slotguard_pairs.csv": effects,
        "slotguard_gate.csv": gates,
    }


def run(val, adr, root, paired, stage, first, published):
    private(root)
    if first and published:
        raise ValueError("Invalid stage or reference access")
    study = root / "slot_guard"
    out = study / stage
    out.mkdir(parents=True, exist_ok=True)
    ids = range(1, 9) if first else range(1, 501)
    part = "first" if first else "all"
    stamp = {
        "code": digest(Path(__file__)),
        "spec": digest(SPEC),
        "inputs": [EXEC, JEXEC, DEV, DRAW],
        "helpers": signature(
            (
                "fit_stitch_address_table",
                "audit_ordered_instructions",
                "audit_seam_menus",
                "score_stitch_program",
                "score_rule_recovery",
                "cluster_plan_rules",
                "prepare_anonymous",
                "score_coupled_images",
                "probe_mate_length",
            )
        ),
        "source": config(paired),
        "core": [digest(Path(m.__file__)) for m in (base, paired_walk, core)],
    }
    pred = None
    if stage == "grade":
        pred = study / "predict"
        base.check(pred, "all")
        if (
            read(pred / "protocol.json") != stamp
            or len(read(pred / "all/done.json")["files"]) != 500
        ):
            raise ValueError("Invalid predictions")
        stamp.update(
            pred=digest(pred / "all/done.json"),
            previous=GRADE,
            grade=digest(root / "slot_joint/grade/all/done.json"),
        )
    stream = grade(root, pred, ids) if pred else predict(val, adr, root, paired, ids)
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
        obj = {**r, "source": source}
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
    p.add_argument("stage", choices=("predict", "grade"))

    p.add_argument("--first", action="store_true")
    p.add_argument("--published", action="store_true")
    run(**vars(p.parse_args()))
