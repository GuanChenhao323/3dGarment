"""Draw count-conditioned plans and check their geometric correspondence."""

import argparse
import json
from pathlib import Path

import torch
from draw_conditional_links import backbone, control, draw, heads, load, receivers
from grade_redraw import BASE, assess, project_metrics
from score_stitch_program import parse_output, reference
from seam_fragments import signature

from experiments.structure import audit_novel_counts as old
from experiments.structure import audit_vector_intervals as match
from experiments.structure.audit_vector_correspondence import assignment
from sewable.gen.stitch_program import compact

SPEC = Path("docs/novel-count-drawings.md")
STUDY = "draw_novel_counts"
ARMS = ("first", "totals", "profile")
ARCHIVES = {
    old.STUDY: "3caa104fd26a9ebc7cb32af321d380aa0ba7b35ddaf8b77c262afecf4b7df90c",
    "count_conditioning_v2": old.ARCHIVES["count_conditioning_v2"],
    "profile_conditioning": old.ARCHIVES["profile_conditioning"],
    "draw": match.prev.ARCHIVES["draw"],
    "plans": "ba255856330d6335df1b80054a2685f8ede2519a518cbff4db827e2049031ec1",
    "typed_construction_grade": BASE,
}
FIELDS = (
    "incidence",
    "oriented",
    "exact",
    "valid",
    "drawing_failed",
    "relation_rejected",
    "solver_failed",
    "complete",
    "signed",
    "t1_fail",
    "t2",
    "verified",
    "signed_verified",
    "joint",
    "signed_joint",
    "fixed",
    "harmed",
    "iou_ppm",
    "f1_ppm",
)
STAGES = (
    "drawing_failed",
    "short_panels",
    "short_edges",
    "panel_assignment",
    "edge_assignment",
    "change_count",
    "change_occupancy",
    "change_partner",
    "complete",
)


def context(features, data, serial, plain, relations, fit, prior, trained, paired):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    net, x, cfg = backbone(features, data, serial, plain, "val")
    recv, short = receivers(fit, cfg, plain, relations, False)
    vec, small = control(prior, cfg, plain, relations, fit)
    models = load(trained, cfg, plain, relations)
    if (
        short
        or small
        or len(x) != 500
        or cfg["paired"] != old.digest(paired / "paired.json")
    ):
        raise ValueError("Wrong fit")
    return (net, x, heads(relations, plain, cfg), recv["independent"], vec, models)


def make(ctx, i, actions, base, pilot):
    owners = {}
    entries = {}
    seen = {}
    for k, t in actions.items():
        owner = seen.setdefault(tuple(t), k)
        owners[k] = owner
        if owner != k:
            continue
        if pilot or k != "first":
            z = draw(ctx, i, t, False)["entries"]["separate"]
            if k == "first" and compact(z) != compact(base):
                raise ValueError("Control replay")
        entries[k] = base if k == "first" else z
    return {"owners": owners, "entries": entries}


def grade(entry, top, ref, target, truth):
    r = assess(entry, ref, truth, target, top)
    z = r["scores"]
    info = {"signed": 0, "signed_verified": 0, "signed_joint": 0}
    stage = "drawing_failed"
    if not z["drawing_failed"]:
        obj = entry["drawing"]["geometry"]
        p = parse_output(compact(obj), "geometry")[0]
        gt, commands = truth
        trace = r["proof"]["initial"]["correspondence"]
        stage = assignment(p, gt, z, trace)
        a = match.assignments(p, gt)["original"]
        if a["complete"] != z["complete"] or a["signed"] > top["oriented"]:
            raise ValueError("Inconsistent initial matching")
        info["signed"] = a["signed"]
        if a["complete"] and z["valid"]:
            q = match.restore(p, **entry["solution"]["step"])
            b = match.assignments(q, gt)["original"]
            g = match.grade(p, q, obj, entry["rules"], gt, commands, a, b)
            if any(g[k] != z[k] for k in ("complete", "verified", "joint")):
                raise ValueError("Changed verification")
            info.update(g)
    scores = {**z, **info, **{k: top[k] for k in ("incidence", "oriented", "exact")}}
    return {"scores": scores, "stage": stage, "proof": r["proof"]}


def summarize(items):
    counts = {k: sum(x["scores"][k] for x in items) for k in FIELDS}
    stages = {"stage_" + k: sum(x["stage"] == k for x in items) for k in STAGES}
    if (
        sum(stages.values()) != len(items)
        or stages["stage_complete"] != counts["complete"]
    ):
        raise ValueError("Missing failures")
    return {**counts, **stages}


def tables(rows):
    if len(rows) != 42 or len({r["rank"] for r in rows}) != 42:
        raise ValueError("Wrong population")
    totals = []
    pairs = []
    for group in (
        "all",
        "miss",
        "outside",
        "signed_profile",
        "signed_exact",
        "signed_other",
    ):
        sub = [r["grades"] for r in rows if group == "all" or group in r["tags"]]
        for arm in ARMS:
            totals.append(
                {
                    "group": group,
                    "arm": arm,
                    "n": len(sub),
                    **summarize([x[arm] for x in sub]),
                }
            )
        for a, b in (("first", "totals"), ("first", "profile"), ("totals", "profile")):
            for metric in (
                "oriented",
                "complete",
                "signed",
                "verified",
                "signed_verified",
                "signed_joint",
                "t1_fail",
            ):
                delta = [x[b]["scores"][metric] - x[a]["scores"][metric] for x in sub]
                pairs.append(
                    {
                        "group": group,
                        "before": a,
                        "after": b,
                        "metric": metric,
                        "n": len(sub),
                        "gain": delta.count(1),
                        "loss": delta.count(-1),
                    }
                )
    return {"novel_drawings.csv": totals, "novel_drawings_pairs.csv": pairs}


def evaluate(data, actions, prior, control, ref):
    target = old.structure(json.loads(ref["geometry_text"]))
    truth = reference(ref)
    grades = {}
    for arm, t in actions.items():
        owner = data["owners"][arm]
        if actions[owner] != t:
            raise ValueError("Wrong reuse")
        level = old.compare(old.shape(t), target)
        for k in ("incidence", "oriented", "exact"):
            if level[k] != prior["stats"][arm + "_" + k]:
                raise ValueError("Wrong stream")
        if owner == arm:
            result = grade(data["entries"][owner], level, ref, target, truth)
            if arm == "first":
                z = project_metrics(control["scores"]["separate"], level)
                if any(result["scores"][k] != v for k, v in z.items()):
                    raise ValueError("Wrong control scores")
            grades[arm] = result
        else:
            grades[arm] = {**grades[owner], "proof": {"owner": owner}}
    tags = []
    if prior["group"] == "miss":
        tags.append("miss")
    if prior["stats"]["outside"]:
        tags.append("outside")
    if prior["stats"]["profile_oriented"]:
        tags.extend(
            [
                "signed_profile",
                "signed_exact" if prior["stats"]["profile_exact"] else "signed_other",
            ]
        )
    return {"grades": grades, "tags": tags}


def save(out, part, rows, published, extra=None):
    if published:
        old.base.check(out, part)
    files = {}
    for obj in rows:
        f = out / f"case_{obj['rank']:03d}.json"
        obj = json.loads(compact({"source": old.digest(out / "protocol.json"), **obj}))
        if not published:
            old.record_json(f, obj)
        if old.read(f) != obj:
            raise ValueError("Changed pilot or published row")
        files[f.name] = old.digest(f)
    if not published:
        old.finish(out, part, files, extra)
    old.base.check(out, part)
    for name, t in (extra or {}).items():
        if old.render(t) != (out / part / name).read_bytes() or (
            published and old.render(t) != Path("reports", name).read_bytes()
        ):
            raise ValueError("Stale report")
    print(out.name, part, old.digest(out / part / "done.json"), flush=True)


@torch.no_grad()
def run(
    features,
    data,
    serial,
    plain,
    relations,
    fit,
    prior,
    trained,
    root,
    paired,
    refs,
    published,
):
    old.private(root)
    archives = {d: (root / d, old.bind(root / d, h)) for d, h in ARCHIVES.items()}

    def get(d, i):
        return old.checked(*archives[d], i)

    weights = [
        old.digest(p / "done.json") for p in (plain, relations, fit, prior, trained)
    ]
    if weights != old.read(root / "draw/protocol.json")["weights"]:
        raise ValueError("Changed weights")
    ids = [i for i in range(1, 501) if get(old.STUDY, i)["novel"]]
    if len(ids) != 42:
        raise ValueError("Wrong count")
    out = root / STUDY
    pred = out / "drawings"
    stamp = {
        "code": old.digest(Path(__file__)),
        "spec": old.digest(SPEC),
        "archives": ARCHIVES,
        "weights": weights,
        "paired": old.digest(paired / "paired.json"),
        "refs": old.digest(refs),
        "helpers": signature(
            (
                "draw_conditional_links",
                "grade_redraw",
                "grade_neutral_joint",
                "score_stitch_program",
                "draw_panel_vectors",
                "predict_receiver",
            )
        ),
    }
    for path in (out, pred):
        if not published:
            path.mkdir(exist_ok=True)
            old.record_json(path / "protocol.json", stamp)
        if old.read(path / "protocol.json") != stamp:
            raise ValueError("Changed sources")
    ctx = (
        None
        if published
        else context(
            features, data, serial, plain, relations, fit, prior, trained, paired
        )
    )
    for part, ranks in (("first", ids[:8]), ("all", ids)):
        drawings = []
        for i in ranks:
            c = get("count_conditioning_v2", i)["plans"]
            actions = {
                "first": c["joint"]["actions"],
                "totals": c["exact_counts"]["actions"],
                "profile": get("profile_conditioning", i)["plan"]["actions"],
            }
            raw = get("draw", i)
            baseline = raw["drawings"][raw["owners"]["joint"]]["entries"]["separate"]
            if actions["first"] != get("plans", i)["plans"]["joint"]["actions"]:
                raise ValueError("Joint changed")
            if published:
                x = old.read(pred / f"case_{i:03d}.json")
                res = {k: x[k] for k in ("owners", "entries")}
            else:
                res = make(ctx, i, actions, baseline, i in ids[:8])
            drawings.append({"rank": i, "actions": actions, **res})
        save(pred, part, drawings, published)
        truth = old.cohort(paired, refs)
        files = old.read(pred / part / "done.json")["files"]
        rows = []
        for i in ranks:
            r = old.checked(pred, files, i)
            payload = evaluate(
                r,
                r["actions"],
                get(old.STUDY, i),
                get("typed_construction_grade", i),
                truth[i - 1],
            )
            rows.append({"rank": i, "input": files[f"case_{i:03d}.json"], **payload})
        save(out, part, rows, published, tables(rows) if part == "all" else None)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in (
        "features",
        "data",
        "serial",
        "plain",
        "relations",
        "fit",
        "prior",
        "trained",
        "root",
        "paired",
        "refs",
    ):
        p.add_argument(name, type=Path)
    p.add_argument("--published", action="store_true")
    run(**vars(p.parse_args()))
