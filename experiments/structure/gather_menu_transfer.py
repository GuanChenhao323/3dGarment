"""Reference-assisted gather selection on the independently matched S329 drawings."""

import argparse
from pathlib import Path

import torch
from compare_visible_repairs import pair
from predict_stitch_program import digest, read
from seam_fragments import signature

from experiments.structure import grade_description_commands as history
from experiments.structure import scale_exchange as exchange
from sewable.gen.stitch_program import expand

store = exchange.store
base = exchange.base
pred = exchange.pred
audit = history.audit
SPEC = Path("docs/gather-menu-transfer.md")
STUDY = "gather_menu_transfer"
ARCHIVES = {
    **history.ARCHIVES,
    pred.STUDY: exchange.PLANS,
    exchange.STUDY: "99e4461a0e3850c6b28237404081823cb23c9c7c4059c55a9ad025a8193ba0ac",
}
ARMS = ("aligned", "near", "center")
FIELDS = (*audit.FIELDS, *audit.EXTRA)


def choose(points, errors):
    """Keep passing medians. Otherwise choose an admissible point without solving."""
    if len(points) != len(errors) or not points:
        raise ValueError("Incomplete menu")
    if errors[0] <= 3:
        return 0, 0
    live = [k for k, e in enumerate(errors) if e <= 3]
    if not live:
        return None
    return min(live, key=lambda k: abs(points[k] - points[0])), min(
        live, key=errors.__getitem__
    )


def proposals(controls, groups, grids, bank, truth, links):
    slots, active = groups
    candidates = {k: [0] * len(active) for k in ARMS[1:]}
    errors = {}
    if len(links) != len(truth) or any(l["source"] != "gt_match" for l in links):
        return "incomplete", None
    for i, (op, (h, j, t), link) in enumerate(zip(controls, slots, links, strict=True)):
        if link["stitch"] != i:
            raise ValueError("Missing stitch")
        a, b = link["gt"]
        kind, side, value, length = truth[pair(a, b)]
        target = (kind, tuple(a) == side, value, length)
        key = h, j
        if key not in grids or t not in grids[key][0] or not op or op[0] != "gather":
            if not base.accepted(op, target):
                return "frozen", None
            continue
        if kind != "gather" or (op[1] == 0) != target[1]:
            return "frozen", None
        points = grids[key][1]
        current = errors.setdefault(key, [0.0] * len(points))
        for k, p in enumerate(points):
            v = pred.code(bank[h][j][0][t], p)
            e = abs(v[2] - value) * length / value
            if (e <= 3) != base.accepted(v, target):
                raise ValueError("Tolerance disagreement")
            current[k] = max(current[k], e)
    for key, values in errors.items():
        choice = choose(list(grids[key][1]), values)
        if choice is None:
            return "empty", None
        for k, v in zip(ARMS[1:], choice, strict=True):
            candidates[k][active.index(key)] = v
    if not any(candidates["near"]):
        return "correct", None
    return "change", candidates


def evaluate(m, grids, ref, items, sig):
    old, raw, b, row, test = items
    source = pred.pred.STUDY
    if (
        any(x["input"][source] != sig[source] for x in (old, raw, row, test))
        or test["input"][pred.STUDY] != sig[pred.STUDY]
        or old["input"][history.old.pred.STUDY] != sig[history.old.pred.STUDY]
    ):
        raise ValueError("Unpaired outputs")
    d = raw["drawing"]
    plan = b["plans"]["joint"]
    ctrl = raw["rules"]["aligned"]
    if (
        d["status"] != "ok"
        or d["geometry"]["stitches"] != plan["stitches"]
        or ctrl != row["outputs"]["median"]
    ):
        raise ValueError("Original drawing drift")
    obj = d["geometry"]
    groups = pred.allocate(plan, ctrl, m, grids)
    gt = audit.reference(ref)
    truth = audit.expected(*gt)
    initial, tr, p = audit.initial(d, *gt, None)
    trace = audit.as_trace(tr)
    links = trace["correspondence"]
    a = audit.score(truth, obj["stitches"], expand(obj, ctrl), links)["all"]
    hist = old["scores"]["joint_aligned"]
    if (
        a["complete"] != hist["complete"]
        or a["full_rule"] != hist["full_rule"]
        or a["three"] != hist["hits"]
    ):
        raise ValueError("Control mismatch")
    reason, choices = proposals(ctrl, groups, grids, m["bank"], truth, links)
    if (reason == "correct") != bool(a["full_rule"]) or (
        reason == "incomplete"
    ) == bool(a["complete"]):
        raise ValueError("Inconsistent gate")
    scores = {"aligned": {k: hist[k] for k in FIELDS}}
    miss = test["arms"]["joint"] > 0
    result = {
        **{k: old[k] for k in ("group", "unseen", "novel")},
        "miss": int(miss),
        "gather": int(miss and test["type"]["gather"]),
        "reason": reason,
        "changed": int(choices is not None),
        "computed": 0,
        "different": 0,
        "scores": scores,
    }
    if choices is None:
        scores.update(dict.fromkeys(ARMS[1:], scores["aligned"]))
        return result
    rules = {k: pred.emit(ctrl, groups, x, grids, m) for k, x in choices.items()}
    for codes in rules.values():
        if any(
            c != o and (not c or not o or c[0] != "gather" or c[:2] != o[:2])
            for c, o in zip(codes, ctrl, strict=True)
        ):
            raise ValueError("Not a gather-only intervention")
        if not audit.score(truth, obj["stitches"], expand(obj, codes), links)["all"][
            "full_rule"
        ]:
            raise ValueError("Incorrect command")
    solution = history.old.pred.height.exe.legacy.transfer(d, raw, rules)
    ctx = audit.mapping_of(p, ref, trace)
    issues = audit.failures(p)
    exact = old["exact"]["joint"]
    proofs = {}
    for k, codes in rules.items():
        sol = solution["solutions"][k]
        if k == "center" and rules["near"] == codes:
            scores[k] = scores["near"]
            proofs[k] = {"owner": "near"}
            continue
        z, q, proofs[k] = audit.geometry(p, ctx, trace, initial, issues, sol, exact)
        s = audit.program(
            q, z, expand(obj, codes), truth, obj["stitches"], trace, exact
        )
        if s["peak_um"] > 10000 or not s["full_rule"]:
            raise ValueError("Movement or command changed")
        scores[k] = {f: s[f] for f in FIELDS}
    result.update(
        choices=choices,
        computed=solution["computed"],
        different=int(rules["near"] != rules["center"]),
        projection=solution,
        proof=proofs,
    )
    return result


def tables(rows):
    out = []
    contrasts = []
    for name, n in (
        ("all", 500),
        ("miss", 78),
        ("gather", 68),
        ("changed", None),
        ("unseen", 111),
        ("novel", 42),
    ):
        sub = [r for r in rows if name == "all" or r[name]]
        if n is not None and len(sub) != n:
            raise ValueError("Cohort changed")
        info = {
            "group": name,
            "n": len(sub),
            "computed": sum(r["computed"] for r in sub),
            "different": sum(r["different"] for r in sub),
            **{
                k: sum(r["reason"] == k for r in sub)
                for k in ("incomplete", "frozen", "empty", "correct", "change")
            },
        }
        for k in ARMS:
            scores = [r["scores"][k] for r in sub]
            metrics = {f: sum(s[f] for s in scores) for f in FIELDS}
            metrics["peak_um"] = max((s["peak_um"] for s in scores), default=0)
            for f in ("iou_ppm", "f1_ppm", "cd_um"):
                metrics[f] = round(metrics[f] / max(1, len(sub)))
            out.append({**info, "arm": k, **metrics})
        for k, c in (("center", "aligned"), ("near", "aligned"), ("center", "near")):
            for field in (
                "joint",
                "verified",
                "t2",
                "t1_fail",
                "self_pass",
                "directed",
                "stable_cut",
            ):
                vals = [r["scores"][k][field] - r["scores"][c][field] for r in sub]
                contrasts.append(
                    {
                        "group": name,
                        "arm": k,
                        "control": c,
                        "metric": field,
                        "higher": vals.count(1),
                        "lower": vals.count(-1),
                    }
                )
    score = {(x["group"], x["arm"]): x for x in out}
    a = score["all", "aligned"]
    if (a["complete"], a["full_rule"], a["joint"]) != (191, 103, 82):
        raise ValueError("Incorrect Aligned deployment")
    g = score["gather", "aligned"]
    z = score["changed", "center"]
    gate = {
        "pairing": int(g["complete"] >= 34),
        "projection": int(z["n"] > 0 and 2 * z["joint"] >= z["n"]),
        "position": int(abs(z["joint"] - score["changed", "near"]["joint"]) >= 5),
    }
    return {
        "gather_menu_scores.csv": out,
        "gather_menu_changes.csv": contrasts,
        "gather_menu_gate.csv": [gate],
    }


def run(root, paired, refs, data, full, published):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    cfg, m = base.old.p.check(root, paired, refs)
    meta = read(root / history.old.STUDY / "protocol.json")
    if (
        meta["paired"] != cfg["paired"]
        or meta["refs"] != digest(refs)
        or meta["code"] != digest(Path(history.old.__file__))
    ):
        raise ValueError("Different reference source")
    grids = pred.fit.law.catalog(root, data, cfg, m)
    tag = {
        "spec": digest(SPEC),
        "code": digest(Path(__file__)),
        "paired": cfg["paired"],
        "refs": meta["refs"],
        "archives": ARCHIVES,
        "modules": [
            digest(Path(v.__file__))
            for v in (
                exchange,
                pred,
                base,
                store,
                pred.fit.law,
                history.old.pred.height.exe.legacy,
            )
        ],
        "helpers": signature(
            (
                "grade_neutral_joint",
                "score_rule_recovery",
                "score_coupled_images",
                "score_stitch_vertex",
                "run_free_boundary",
                "predict_receiver",
                "predict_bundle_axis",
                "solve_local_seam_graph",
                "guard_cut_geometry",
            )
        ),
    }
    if full:
        store.old.base.check(root / STUDY, "first")
    pop = store.old.cohort(paired, refs)
    store.stage(
        root,
        STUDY,
        tag,
        full,
        published,
        lambda i, items, sig: evaluate(m, grids, pop[i - 1], items, sig),
        tables,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "paired", "refs", "data"):
        p.add_argument(k, type=Path)
    for k in ("full", "published"):
        p.add_argument("--" + k, action="store_true")
    run(**vars(p.parse_args()))
