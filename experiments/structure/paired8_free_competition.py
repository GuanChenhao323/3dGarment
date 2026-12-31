"""Hold both 8B drawings fixed and change only free-edge competition in the matcher."""

import argparse
from pathlib import Path

from predict_stitch_program import digest, read
from score_rule_recovery import expected, pair
from seam_fragments import signature

from experiments.structure import paired8_signed_residual as prev

geom = prev.directed.geom
metrics = prev.directed.metrics
store = prev.store
base = prev.base
ARCHIVES = {
    **prev.ARCHIVES,
    prev.STUDY: "4887d8aaa2de303b32569b1cc134b53200b18faca00b7a5a7255d5f05ed88c43",
}
STUDY = "paired8_free_competition"
SPEC = Path("docs/paired8-free-edge-competition.md")
METHODS = (*geom.VARIANTS, "constrained")
ARMS = (prev.prev.G, prev.prev.P)


def assignments(p, gt):
    a, b = geom.system(p), geom.system(gt)
    panels = {x: y for x, y, _ in metrics.match_panels(p, gt)["pairs"]}
    maps = {k: {} for k in geom.VARIANTS}
    scores = {}
    for x, y in panels.items():
        left, right = p.panels[x], gt.panels[y]
        ls, rs = ({e for _, e in v} for v in (a[0][x], b[0][y]))
        if not ls or not rs:
            continue
        la, ra = (
            geom.samples(
                panel, metrics.polygon_centroid(metrics.panel_outline(panel)), used
            )
            for panel, used in ((left, ls), (right, rs))
        )
        result, cost = geom.edge_maps(la, ra, ls, rs)
        for k, matching in result.items():
            maps[k].update({(x, i): (y, j) for i, j in matching})
        scores.update({((x, i), (y, j)): c for (i, j), c in cost.items()})
    maps["constrained"] = geom.optimum(a, b, panels, scores)
    valid = {
        k: m if m and geom.signed(a, b, panels, m) else None for k, m in maps.items()
    }
    return panels, valid


def measure(q, ops, truth, mapping):
    length = command = 1
    for op in ops:
        x, y = map(tuple, op[1:3])
        u, v = mapping[x], mapping[y]
        kind, donor, value, L = truth[pair(u, v)]
        if donor not in (u, v):
            raise ValueError("Donor")
        addr = (x, y) if u == donor else (y, x)
        reference = (kind, *addr, value)
        length &= int(base.residual(q, reference) <= 3)
        command &= int(
            prev.quality(
                (op[0], True, op[3] if len(op) > 3 else None, None),
                (kind, u == donor, value, L),
            )
            == 4
        )
    return length, command


def evaluate(p, gt, truth, draw, grade, k, limit):
    arm, policy = k.split("_")
    q, ops = base.reconstruct(p, draw["drawings"][arm]["variants"], policy)
    p0, initial = assignments(p, gt)
    if limit["panels"] != int(initial["constrained"] is not None):
        raise ValueError("Panel limit")
    p1, final = (
        (p0, initial)
        if not grade["results"][k]["moved"]
        and all((v.vertices == q.panels[x].vertices).all() for x, v in p.panels.items())
        else assignments(q, gt)
    )
    proof = grade["proof"][arm]
    if bool(initial["original"]) != bool(limit["complete"]):
        raise ValueError("Original map")
    if limit["complete"]:
        before = prev.directed.address(p, gt, proof["initial"])[0]
        if initial["original"] != before:
            raise ValueError("Original endpoints")
    if limit["verified"]:
        post = proof["post"]
        after = prev.directed.address(
            q, gt, post[post[policy].get("owner", policy)]["correspondence"]
        )[0]
        if after != final["original"] or after != initial["original"]:
            raise ValueError("Verified map")
    seen = {}
    marks = {}
    for m, a in initial.items():
        stable = int(bool(a) and a == final[m] and p0 == p1)
        if not a:
            residual = command = 0
        else:
            key = tuple(sorted(a.items()))
            if key not in seen:
                seen[key] = measure(q, ops, truth, a)
            residual, command = seen[key]
        ok = stable * residual * (1 - limit["cut"])
        joint = ok * command * limit["own"]
        if (
            residual > limit["panel_residual"]
            or command > limit["commands"]
            or command * residual > limit["panel_together"]
            or joint > limit["optimistic"]
            or (m == "original" and (ok < limit["verified"] or joint < limit["joint"]))
        ):
            raise ValueError("Incompatible result")
        marks[m] = {
            "match": int(bool(a)),
            "post": int(bool(final[m])),
            "stable": stable,
            "residual": residual,
            "command": command,
            "clean": ok,
            "joint_proxy": joint,
            "different": int(a != initial["original"]),
        }
    return {
        "marks": marks,
        "initial": {m: sorted(a.items()) if a else [] for m, a in initial.items()},
        "final": {m: sorted(a.items()) if a else [] for m, a in final.items()},
        "original": limit,
    }


def assess(i, items, get, cases, texts, ref):
    history, _, previous = items
    draw, grade, sig = get(i)
    if sig != history["input"] or any(
        cases[i - 1][x] != ref[x] for x in ("design_id", "garment_id", "images")
    ):
        raise ValueError("Mismatched inputs")
    gt, graph = base.reference(ref)
    truth = expected(gt, graph)
    result = {}
    for k in ARMS:
        if k in previous["scores"]:
            arm = k.split("_")[0]
            p = base.parse_output(texts[arm][i - 1], arm)[0]
            result[k] = evaluate(p, gt, truth, draw, grade, k, previous["scores"][k])
    return {"outputs": result}


def tables(rows):
    summary = []
    changes = []
    for k in ARMS:
        seq = [r["outputs"][k] for r in rows if k in r["outputs"]]
        for g in ("all", "complete", "missing", "discordant", "compatible", "other"):

            def member(z, g=g):
                if g == "all":
                    return True
                if g == "missing":
                    return not z["complete"]
                if g == "compatible":
                    return z["discordant"] and z["residual"]
                if g == "other":
                    return not z["complete"] and not z["discordant"]
                return z[g]

            sub = [r for r in seq if member(r["original"])]
            n = 500 if g == "all" else len(sub)
            for m in METHODS:
                stats = [r["marks"][m] for r in sub]
                summary.append(
                    {
                        "arm": k,
                        "subset": g,
                        "method": m,
                        "n": n,
                        "signed": len(sub),
                        **{a: sum(r[a] for r in stats) for a in seq[0]["marks"][m]},
                    }
                )
                for a in ("match", "stable", "clean", "joint_proxy"):
                    d = [r["marks"][m][a] - r["marks"]["original"][a] for r in sub]
                    changes.append(
                        {
                            "arm": k,
                            "subset": g,
                            "method": m,
                            "metric": a,
                            "gain": d.count(1),
                            "loss": d.count(-1),
                        }
                    )
    kept = sum(
        r["loss"]
        for r in changes
        if r["method"] == "sewn" and r["subset"] == "all" and r["metric"] == "clean"
    )
    selected = [
        r for r in summary if r["method"] == "sewn" and r["subset"] == "compatible"
    ]
    if sum(r["n"] for r in selected) != 7:
        raise ValueError("Population changed")
    wins = sum(r["clean"] for r in selected)
    gate = {"wins": wins, "losses": kept, "passes": int(wins >= 4 and not kept)}
    return {
        "paired8_free_" + k + ".csv": v
        for k, v in (("scores", summary), ("changes", changes), ("gate", [gate]))
    }


def run(root, val, addr, refs, full, published):
    hashes, get, _, cases, texts, refs_data = base.load_sources(val, addr, refs)
    cfg = read(root / prev.STUDY / "protocol.json")
    if cfg["code"] != digest(Path(prev.__file__)):
        raise ValueError("Changed previous study")
    tag = {
        "code": digest(Path(__file__)),
        "refs": digest(refs),
        "archives": ARCHIVES,
        "spec": digest(SPEC),
        "hashes": hashes,
        "validation": base.DEVELOPMENT,
        "modules": [
            digest(Path(x.__file__))
            for x in (prev, store, prev.directed, geom, metrics)
        ],
        "helpers": signature(
            (
                "match_witness",
                "paired8_transfer",
                "audit_ordered_instructions",
                "audit_ordered_bundles",
                "score_rule_recovery",
                "score_stitch_program",
                "grade_stitch_addresses",
                "repair_rectangular_panels",
            )
        ),
    }
    if full:
        store.old.base.check(root / STUDY, "first")
    store.stage(
        root,
        STUDY,
        tag,
        full,
        published,
        lambda i, items, sig: assess(i, items, get, cases, texts, refs_data[i - 1]),
        tables,
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "val", "addr", "refs"):
        cli.add_argument(k, type=Path)
    for k in ("full", "published"):
        cli.add_argument("--" + k, action="store_true")
    run(**vars(cli.parse_args()))
