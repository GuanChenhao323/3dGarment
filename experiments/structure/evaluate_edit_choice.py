"""Choose from sealed edit pools without using development references."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from check_plan_evidence import render
from cluster_plan_rules import cluster
from direct_gather_mode import finish
from draw_port_stream import checked
from grade_typed_links import SUPPORT
from plan_conditional_links import PILOT, private
from plan_typed_links import attach
from predict_stitch_program import digest, read, record_json

from experiments.structure import evaluate_recurring as historic
from experiments.structure import train_edit_choice as learner
from experiments.structure import visual_residual as visual
from sewable.gen.stitch_program import compact

DRAW = "6fa54d9650711fd6b99dc2485d76a278571c8c671938cab7ccff59b74e04b3fb"
GRADE = "cadff30dbacb657e8cc05f712f5019cf29b33ac6ea71f4c46c749a51b6e64469"
METHODS = ("typed", "joint", *learner.ARMS)
METRICS = ("both", "incidence", "oriented", "exact", "kind", "direction", "full")


def no_keep(features, rule):
    w = np.array(rule["weights"])
    w[0] = 0.0
    return int(np.argmax(features[:, : len(w)] @ w))


def execute(features, data, serial, plain, root, paired, ids, train, src):
    ws = visual.workspace(features, data, serial, plain, root, paired)
    dec = ws["dec"]
    index = read(src / "all/done.json")["files"]
    for i in ids:
        j = i - 1
        p = checked(src, index, i)
        v = p["plans"]["typed"]
        donors = ws["y"][ws["neighbors"][j]]
        menu = visual.menu(
            v, dec, ws["ports"], donors, ws["merged"][j], ws["spaces"], j
        )
        changes, a, b, scores, _, old, weights = menu
        if (
            p["indices"] != visual.fit.checksum(np.stack([a, b]))
            or p["scores"]
            != visual.fit.checksum(
                np.stack([scores[k] for k in ("raw", "white", "joint", "shift")])
            )
            or len(a) != p["size"]
            or p["components"] != json.loads(compact(changes))
            or p["input"] != ws["files"][f"case_{i:03d}.json"]
            or old != {k: y["index"] for k, y in p["details"].items()}
        ):
            raise ValueError("Unpaired proposals")
        x = learner.describe(dec, v, donors, ws["spaces"], j, menu)
        rules = train["rules"]
        chosen = {
            "typed": 0,
            "joint": old["joint"],
            **{k: learner.select(x, rules[k]) for k in learner.ARMS},
        }
        result = {}
        outside = {}
        marks = {}
        for k, t in chosen.items():
            sel = visual.edit(dec.offsets[:-1] + v["picks"], changes, a[t], b[t])
            out = attach(dec, dec.unpack(sel, *weights), ws["bank"], ws["z"][j])
            if k in ("typed", "joint") and json.loads(compact(out)) != p["plans"][k]:
                raise ValueError("Original changed")
            outside[k] = int(tuple(dec.codes[sel]) not in ws["catalog"])
            result[k] = out
            marks[k] = {
                "index": t,
                "pieces": int(x[t, 1]),
                "no_keep": no_keep(x, rules[k]) if k in rules else t,
            }
        yield {
            "rank": i,
            "input": p["input"],
            "plans": result,
            "outside": outside,
            "choices": marks,
            "features": visual.fit.checksum(x),
            "previous": index[f"case_{i:03d}.json"],
        }


def grade(root, paired, refs, ids, pred):
    d = root / visual.STUDY / "grade"
    if (
        digest(d / "all/done.json") != GRADE
        or digest(refs) != read(d / "protocol.json")["refs"]
    ):
        raise ValueError("Different references")
    prev = read(d / "all/done.json")["files"]
    index = read(pred / "all/done.json")["files"]
    for i, r in zip(ids, historic.grade(root, paired, refs, pred, ids), strict=True):
        v = checked(d, prev, i)
        p = checked(pred, index, i)
        if (
            r["rank"] != i
            or v["input"] != p["previous"]
            or any(r["scores"][k] != v["scores"][k] for k in ("typed", "joint"))
        ):
            raise ValueError("Different grade")
        for m in METHODS:
            if any(r["scores"][m][k] > v["levels"]["two"][k] for k in METRICS):
                raise ValueError("Outside pool")
        yield {
            **r,
            "choices": p["choices"],
            "available": v["levels"]["two"]["incidence"],
            "mixed": int(v["best"]["joint"]["gap"] is not None),
        }


def tables(rows, train):
    totals = {}
    counts = []
    pairs = []
    for tag, n in SUPPORT.items():
        g = [r for r in rows if tag == "all" or r[tag]]
        if len(g) != n:
            raise ValueError("Missing submissions")
        values = {}
        for m in METHODS:
            v = [r["scores"][m] for r in g]
            c = [r["choices"][m] for r in g]
            t = {
                "support": tag,
                "method": m,
                "n": n,
                **{k: sum(q[k] for q in v) for k in ("valid", *METRICS)},
                "available": sum(r["available"] for r in g),
                "mixed": sum(r["mixed"] for r in g),
                "changed": sum(q["index"] != 0 for q in c),
                "double": sum(q["pieces"] == 2 for q in c),
                "no_keep_flips": sum(q["index"] != q["no_keep"] for q in c),
            }
            totals[tag, m] = t
            counts.append(t)
            values[m] = np.array([[t[k] for k in METRICS] for t in v])
        for m in METHODS:
            if m == "fullscore":
                continue
            dif = values["fullscore"] - values[m]
            for k, v, ci in zip(
                METRICS, dif.T, cluster([r["group"] for r in g], dif), strict=True
            ):
                pairs.append(
                    {
                        "support": tag,
                        "baseline": m,
                        "metric": k,
                        "gain": int((v > 0).sum()),
                        "loss": int((v < 0).sum()),
                        **{
                            h: ci[h]
                            for h in ("groups", "delta_ppm", "lo_ppm", "hi_ppm")
                        },
                    }
                )
    a, b = totals["novel", "fullscore"], totals["novel", "typed"]
    x, y = totals["all", "fullscore"], totals["all", "typed"]
    advance = (
        a["incidence"] >= b["incidence"] + 4
        and a["oriented"] >= b["oriented"] + 3
        and a["incidence"]
        > max(totals["novel", k]["incidence"] for k in ("joint", "planner", "shuffle"))
        and x["incidence"] >= y["incidence"]
        and x["full"] >= y["full"]
    )
    info = [
        {
            **train["info"],
            **{
                k + "_keep_micro": round(train["rules"][k]["weights"][0] * 1e6)
                for k in learner.ARMS
            },
        }
    ]
    return {
        "editchoice_counts.csv": counts,
        "editchoice_pairs.csv": pairs,
        "editchoice_train.csv": info,
        "editchoice_gate.csv": [{"repeat": int(advance)}],
    }


def run(features, data, serial, plain, root, paired, stage, refs, first, published):
    private(root)
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    if first and published or (stage == "grade") != (refs is not None):
        raise ValueError("Reference access")
    part = "first" if first else "all"
    src = root / visual.STUDY / "execute"
    d = root / learner.STUDY
    model = d / "train"
    for folder in (src, model):
        historic.base.check(folder, "all")
    train = read(model / "fit.json")
    h = digest(model / "protocol.json")
    cfg = read(model / "protocol.json")
    if (
        digest(src / "all/done.json") != DRAW
        or visual.stamp(root, paired) != read(src / "protocol.json")
        or cfg["code"] != digest(Path(learner.__file__))
        or train["source"] != h
        or cfg["spec"] != digest(learner.SPEC)
        or cfg["meta"]["lists"] != learner.TRAIN
        or cfg["planner"] != digest(Path(visual.__file__))
        or cfg["columns"] != list(learner.COLUMNS)
    ):
        raise ValueError("Changed training")
    stamp = {
        "training": digest(model / "all/done.json"),
        "code": digest(Path(__file__)),
        "source": DRAW,
        "protocol": h,
    }
    ids = PILOT if first else range(1, 501)
    out = d / stage
    if stage == "grade":
        pred = d / "execute"
        historic.base.check(pred, "all")
        if (
            read(pred / "protocol.json") != stamp
            or len(read(pred / "all/done.json")["files"]) != 500
        ):
            raise ValueError("Selection drift")
        stamp.update(
            {
                "pred": digest(pred / "all/done.json"),
                "grade": GRADE,
                "refs": digest(refs),
            }
        )
        stream = grade(root, paired, refs, ids, pred)
    else:
        stream = execute(features, data, serial, plain, root, paired, ids, train, src)
    if first:
        out.mkdir(exist_ok=True)
        record_json(out / "protocol.json", stamp)
    else:
        historic.base.check(out, "first")
        if read(out / "protocol.json") != stamp:
            raise ValueError("Pilot drift")
    if published:
        historic.base.check(out, part)
    saved = {}
    rows = []
    for i, r in zip(ids, stream, strict=True):
        if r["rank"] != i:
            raise ValueError("Lost input")
        f = f"case_{i:03d}.json"
        obj = json.loads(compact({**r, "source": digest(out / "protocol.json")}))
        if published or not first and i in PILOT:
            if read(out / f) != obj:
                raise ValueError("Case drift")
        else:
            record_json(out / f, obj)
        saved[f] = digest(out / f)
        if stage == "grade":
            rows.append(obj)
        if i % 100 == 0:
            print(stage, i, flush=True)
    extra = tables(rows, train) if rows and not first else {}
    if not published:
        finish(out, part, saved, extra)
    for k, v in extra.items():
        f = out / part / k
        if (
            f.read_bytes() != render(v)
            or published
            and f.read_bytes() != Path("reports", k).read_bytes()
        ):
            raise ValueError("Report drift")
        print(k, digest(f))
    print(stage, part, digest(out / part / "done.json"))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("features", "data", "serial", "plain", "root", "paired"):
        p.add_argument(k, type=Path)
    p.add_argument("stage", choices=("execute", "grade"))
    p.add_argument("--refs", type=Path)
    for k in ("first", "published"):
        p.add_argument("--" + k, action="store_true")
    run(**vars(p.parse_args()))
