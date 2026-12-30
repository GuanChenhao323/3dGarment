"""Certify exact panel ties on signed witnesses missed by independent matching."""

import argparse
from pathlib import Path

from free_boundary_lengths import restore
from predict_stitch_program import digest, read, record_json
from score_stitch_program import parse_output, reference
from seam_fragments import signature

from experiments.structure import grade_simultaneous_transfer as prior
from experiments.structure import optimal_panel_cost as cost
from experiments.structure import signed_panel_cost as search
from sewable.eval import metrics
from sewable.gen.stitch_program import compact, expand

STUDY = "optimal_transfer_ties"
SPEC = Path("docs/optimal-transfer-ties.md")
store = prior.store
ARCHIVES = {
    prior.STUDY: "a0707dda917bb04fa7a8ac1febb63f2e14f83111f3455bbb62d3dc1be28d3cde",
    prior.old.pred.STUDY: prior.ARCHIVES[prior.old.pred.STUDY],
}


def prices(p, gt):
    src, dst = [metrics._geoms(t, 2.0, "centroid") for t in (p, gt)]
    matrix = [[metrics.chamfer_2d(x.samples, y.samples) for y in dst] for x in src]
    scale, slack, extra = cost.panel_cost(matrix)
    return (
        scale,
        {
            (x.name, y.name): slack[i][j]
            for i, x in enumerate(src)
            for j, y in enumerate(dst)
        },
        extra,
    )


def check(raw, final, ops, target, base):
    gt, decl = target
    labels = search.rule.expected(gt, decl)
    a, b = map(search.graph.system, (raw, gt))
    left, right = map(search.components, (a, b))
    commands = {search.rule.pair(*op[1:3]): op for op in ops}
    scale, pre, pre_extra = base
    denom, post, post_extra = prices(final, gt)
    table = {
        k: [[None for y in right] for x in left] for k in ("initial", "common", "edges")
    }
    cache = {}

    def agrees(x, y):
        key = x[0], y[0]
        if key not in cache:
            cache[key] = [
                metrics.match_edges(p.panels[x[0]], gt.panels[y[0]])
                for p in (raw, final)
            ]
        return all(v.get(x[1]) == y[1] for v in cache[key])

    def allows(mapping):
        for u, w in mapping.items():
            v = a[2][u][0]
            if u > v:
                continue
            kind, donor, r, length = labels[search.rule.pair(w, mapping[v])]
            x, y = (u, v) if w == donor else (v, u)
            op = commands[search.rule.pair(u, v)]
            if (
                not search.rule.agreement(kind, r, length, op, x).get("three", 0)
                or prior.audit.residual(final, [kind, x, y, r]) > 3
            ):
                return False
        return True

    for i, x in enumerate(left):
        for j, y in enumerate(right):
            for panels, mapping in search.options(a, b, x, y):
                if not allows(mapping):
                    continue
                excess = sum(pre[p, q] for p, q in panels.items())
                for key, t in table.items():
                    if key != "initial" and any(post[p, q] for p, q in panels.items()):
                        break
                    if key == "edges" and not all(
                        agrees(u, v) for u, v in mapping.items()
                    ):
                        break
                    if t[i][j] is None or t[i][j] > excess:
                        t[i][j] = excess
    val = {k: cost.possible(t) for k, t in table.items()}
    gap = val["initial"]
    if gap is None:
        raise ValueError("Missing simultaneous witness")
    return {
        **{k: int(v == 0) for k, v in val.items()},
        "near": int(0 < gap and gap * 10**8 <= scale),
        "excess": [gap, scale],
        "production": [pre_extra, scale, post_extra, denom],
    }


def evaluate(items, sig, ref):
    grade, entry = items
    if grade["input"][prior.old.pred.STUDY] != sig[prior.old.pred.STUDY]:
        raise ValueError("Unpaired solutions")
    selected = [k for k in prior.ARMS if grade["scores"][k + "_sewn"]["opportunity"]]
    out = {}
    if selected:
        obj = entry["drawing"]["geometry"]
        raw = parse_output(compact(obj), "geometry")[0]
        gt = reference(ref)
        base = prices(raw, gt[0])
        cache = {}
        for k in selected:
            name = "predicted" if k == "emitted" else k
            codes = entry["rules"][name]
            sol = entry["solutions"][name]
            key = compact([sol, codes])
            if key not in cache:
                q = restore(raw, **sol["step"])
                cache[key] = check(raw, q, expand(obj, codes), gt, base)
            out[k] = cache[key]
    return {"results": out, "novel": grade["novel"], "unseen": grade["unseen"]}


def tables(rows):
    data = []
    for k in prior.ARMS:
        cases = [r["results"][k] for r in rows if k in r["results"]]
        gaps = [x["excess"][0] / x["excess"][1] for x in cases]
        data.append(
            {
                "arm": k,
                "n": len(cases),
                **{
                    f: sum(r[f] for r in cases)
                    for f in ("initial", "common", "edges", "near")
                },
                "added_um": round(sum(gaps) * 1000),
                "max_um": round(max(gaps) * 1000),
                "raw_suboptimal": sum(r["production"][0] > 0 for r in cases),
                "final_suboptimal": sum(r["production"][2] > 0 for r in cases),
            }
        )
    a = next(r for r in data if r["arm"] == "aligned")
    return {
        "optimal_transfer_ties.csv": data,
        "optimal_transfer_gate.csv": [
            {"next": "structure" if a["edges"] >= 5 else "motion"}
        ],
    }


def run(root, paired, refs, full, published):
    cfg = read(root / prior.STUDY / "protocol.json")
    if cfg["paired"] != digest(paired / "paired.json") or cfg["refs"] != digest(refs):
        raise ValueError("Wrong population")
    tag = {
        "code": digest(Path(__file__)),
        "spec": digest(SPEC),
        "paired": cfg["paired"],
        "refs": cfg["refs"],
        "archives": ARCHIVES,
        "modules": [
            digest(Path(m.__file__))
            for m in (prior, store, cost, search, search.graph, metrics)
        ],
        "helpers": signature(
            (
                "score_stitch_program",
                "score_rule_recovery",
                "free_boundary_lengths",
                "score_coupled_images",
                "solve_local_seam_graph",
            )
        ),
    }
    pop = store.old.cohort(paired, refs)
    path = root / STUDY
    if full:
        store.old.base.check(path, "first")
    if not full:
        indices = {k: store.old.bind(root / k, h) for k, h in ARCHIVES.items()}
        for i in range(1, 501):
            earlier = store.old.checked(root / prior.STUDY, indices[prior.STUDY], i)
            if earlier["scores"]["aligned_sewn"]["opportunity"]:
                items = [store.old.checked(root / k, v, i) for k, v in indices.items()]
                sig = {k: v[f"case_{i:03d}.json"] for k, v in indices.items()}
                probe = {
                    "rank": i,
                    "input": sig,
                    "output": evaluate(items, sig, pop[i - 1]),
                }
                if not published:
                    path.mkdir(exist_ok=True)
                    record_json(path / "probe.json", probe)
                if probe != read(path / "probe.json"):
                    raise ValueError("Probe mismatch")
                break
    probe = read(path / "probe.json")
    tag["probe"] = digest(path / "probe.json")

    def assess(i, items, sig):
        z = evaluate(items, sig, pop[i - 1])
        if i == probe["rank"] and (z != probe["output"] or sig != probe["input"]):
            raise ValueError("Eligible pilot drift")
        return z

    store.stage(root, STUDY, tag, full, published, assess, tables)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "paired", "refs"):
        p.add_argument(k, type=Path)
    for k in ("full", "published"):
        p.add_argument("--" + k, action="store_true")
    run(**vars(p.parse_args()))
