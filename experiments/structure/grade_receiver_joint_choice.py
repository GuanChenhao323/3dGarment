"""Grade sealed image choices and bound numerical selection under emitted labels."""

import argparse
import json
from pathlib import Path

import numpy as np
from cluster_plan_rules import cluster
from predict_stitch_program import digest, read
from seam_fragments import signature

from experiments.structure import grade_receiver_cover as previous
from experiments.structure import receiver_joint_choice as pred

old = previous.old
prior = old.prior
base = old.base
store = old.store
ARMS = ("median", *pred.ARMS)
STUDY = "grade_receiver_joint_choice"
ARCHIVES = {
    **previous.ARCHIVES,
    previous.STUDY: "3096684f76fc1e4ce4da0e509fdcbdf8d4ec474e2c9e1c589256a6ce4a5acc8a",
    pred.STUDY: "52e47ed2283f0b4c9f97d3b1eb2f62cefdeb82ec11099349175b83de0a6bf787",
}


def limits(p, local, tgt, original):
    sizes, edges = prior.support.named(p)
    src = prior.annotated((sizes, edges), ops=p["operations"])
    options = {k: [v[2]] for k, v in src[1].items()}
    for ids, vectors in local.values():
        for i, ops in zip(ids, zip(*vectors, strict=True), strict=True):
            a, b, _ = edges[i]
            for side, x in enumerate((a, b)):
                choices = [
                    (op[0], op[1] == side, op[2], None)
                    if op
                    else ("seam_equal", False, None, None)
                    for op in ops
                ]
                if choices[0] != options[x][0]:
                    raise ValueError("Wrong median")
                options[x] = choices
    out = {}
    for name, sewn in (("signed", True), ("exact", False)):
        a, b, _ = prior.levels(prior.rings(src, sewn), prior.rings(tgt, sewn), options)
        if a != original["values"][name] or min(b, 3) != min(a, 3):
            raise ValueError("Changed roles")
        out[name] = int(b == 4)
        out[name + "_donor"] = int(a >= 3)
    return out


def assess(s, m, menus, items, sig, ref):
    _, h, _, _, history, orig, _, _, record, coverage, trial = items
    name = pred.old.pred.prior.base.STUDY
    if trial["input"] != {name: sig[name]} or coverage["input"] != {
        k: sig[k] for k in previous.ARCHIVES
    }:
        raise ValueError("Mismatched sources")
    p = h["plans"]["height"]
    local = pred.variable(s, m["bank"], menus, p)
    if len(local) != trial["count"]:
        raise ValueError("Changed menu size")
    for k in pred.ARMS:
        if pred.emit(local, trial["picks"][k], p) != trial["operations"][k]:
            raise ValueError("Different vector")
    gt = base.old.structure(json.loads(ref["geometry_text"]))
    truth = base.expected(*base.reference(ref))
    tgt = prior.annotated(gt, truth=truth)
    scores = old.blind(p, trial["operations"], gt, truth, tgt, orig, history)
    bound = limits(p, local, tgt, orig)
    if (
        scores["median"] != record["blind"]["median"]
        or bound["exact"] > coverage["capacity"]["minimax"]
    ):
        raise ValueError("Previous result mismatch")
    if any(x[k] > bound[k] for x in scores.values() for k in ("signed", "exact")):
        raise ValueError("Bound violation")
    shared = trial["shared"]
    variable = len(local)
    gain = trial["gain"]
    differing = trial["picks"]["separate"] != trial["picks"]["joint"]
    if (
        (gain > 0) != differing
        or gain < 0
        or (
            not shared
            and any(trial["picks"][k] != trial["picks"]["global"] for k in pred.ARMS)
        )
    ):
        raise ValueError("Objective drift")
    support = {
        "variable": int(variable > 0),
        "multiple": int(variable > 1),
        "fallback": int(variable > 0 and not shared),
        "shared": int(shared > 0),
        "multi_shared": int(shared > 0 and variable > 1),
        "full32": int(shared >= 32),
        "gain": int(gain > 0),
        "tie": int(shared > 0 and not gain),
        "shifted": int(trial["operations"]["joint"] != trial["operations"]["shift"]),
    }
    return {
        **{k: history[k] for k in ("novel", "unseen", "group")},
        "support": support,
        "scores": scores,
        "limits": bound,
    }


def decision(t):
    a = t["joint"]
    b = t["median"]
    return {
        "draw": int(
            a["signed"] >= b["signed"] + 5
            and a["signed"]
            > max(t[k]["signed"] for k in ("global", "separate", "shift"))
            and a["exact"] >= b["exact"]
        )
    }


def tables(rows):
    estimates = []
    pairs = []
    support = []
    arrays = []
    for g, n in (("all", 500), ("unseen", 111), ("novel", 42)):
        sub = [r for r in rows if g == "all" or r[g]]
        if len(sub) != n:
            raise ValueError("Different cohort")
        support.append(
            {
                "group": g,
                "n": n,
                **{
                    k: sum(r[a][k] for r in sub)
                    for a in ("support", "limits")
                    for k in rows[0][a]
                },
            }
        )
        for k in ARMS:
            estimates.append(
                {
                    "group": g,
                    "arm": k,
                    "n": n,
                    **{
                        m: sum(r["scores"][k][m] for r in sub)
                        for m in ("changed", "signed", "exact", "named")
                    },
                }
            )
            if k == "joint":
                continue
            for m in ("signed", "exact", "named"):
                d = [r["scores"]["joint"][m] - r["scores"][k][m] for r in sub]
                pairs.append(
                    {
                        "group": g,
                        "control": k,
                        "metric": m,
                        "gain": d.count(1),
                        "loss": d.count(-1),
                    }
                )
                if g == "all":
                    arrays.append(d)
    ci = cluster([r["group"] for r in rows], np.column_stack(arrays))
    intervals = [
        {**row, **{k: v[k] for k in ("groups", "delta_ppm", "lo_ppm", "hi_ppm")}}
        for row, v in zip(pairs[: len(arrays)], ci, strict=True)
    ]
    gate = decision({r["arm"]: r for r in estimates if r["group"] == "all"})
    return {
        "receiver_choice_" + k + ".csv": v
        for k, v in (
            ("scores", estimates),
            ("support", support),
            ("pairs", pairs),
            ("intervals", intervals),
            ("gate", [gate]),
        )
    }


def run(root, paired, refs, full, published):
    cfg = read(root / pred.STUDY / "protocol.json")
    path = root / "regional_fit/all/done.json"
    file = root / pred.training.STUDY / "dictionary.json"
    if not (
        cfg["code"] == digest(Path(pred.__file__))
        and cfg["spec"] == digest(pred.SPEC)
        and digest(file) == cfg["dictionary"] == previous.DICTIONARY
        and cfg["paired"] == digest(paired / "paired.json")
        and digest(path) == cfg["bank"] == pred.old.BANK
        and digest(refs) == read(root / previous.STUDY / "protocol.json")["refs"]
    ):
        raise ValueError("Changed input")
    m = read(path)
    s = pred.old.pred.decoder(m)
    menus = read(file)["books"]["minimax"]
    cases = base.old.cohort(paired, refs)
    tag = {
        "code": digest(Path(__file__)),
        "spec": cfg["spec"],
        "archives": ARCHIVES,
        "dictionary": cfg["dictionary"],
        "paired": cfg["paired"],
        "refs": digest(refs),
        "bank": cfg["bank"],
        "modules": [
            digest(Path(mod.__file__))
            for mod in (pred, prior, previous, old, base, store)
        ],
        "helpers": signature(
            (
                "cluster_plan_rules",
                "audit_ordered_instructions",
                "audit_ordered_bundles",
                "score_coupled_images",
                "grade_typed_links",
                "score_rule_recovery",
            )
        ),
    }

    def process(i, items, sig):
        return assess(s, m, menus, items, sig, cases[i - 1])

    if full:
        store.old.base.check(root / STUDY, "first")
    store.stage(root, STUDY, tag, full, published, process, tables)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "paired", "refs"):
        cli.add_argument(k, type=Path)
    for k in ("full", "published"):
        cli.add_argument("--" + k, action="store_true")
    run(**vars(cli.parse_args()))
