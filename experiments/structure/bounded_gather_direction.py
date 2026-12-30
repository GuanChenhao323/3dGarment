"""Use a command-conditioned drawing to propose tangents for a bounded edit."""

import argparse
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from predict_stitch_program import digest, read
from score_stitch_program import parse_output
from seam_fragments import signature

from experiments.structure import early_gather_draw as model
from experiments.structure import turning_seams as turn
from sewable.gen.stitch_program import compact, expand

prior = model.prior
vectors = prior.vectors
train = prior.train
store = prior.store
SPEC = Path("docs/bounded-gather-direction.md")
STUDY = "bounded_gather_direction"
ARCHIVES = {k: v for k, v in model.ARCHIVES.items() if k != model.MENU}
ARMS = ("standard", "edited", "reflected")
STOP = ("linear", "unknown", "degenerate", "cut", "iterations", "accepted", "invalid")


def request(ops, length):
    best = None
    for i, op in enumerate(ops):
        if op[0] != "gather":
            continue
        y = length(tuple(op[2]))
        if y <= 0:
            continue
        for sign in (1, -1):
            value = op[3] + sign * 25.0 / y
            if 1.1 <= value <= 3:
                if best is None or y > best[1]:
                    best = (i, y, value)
                break
    return best


def direction(original, proposal, reflect):
    size = np.linalg.norm(proposal)
    if not np.isfinite(size) or size < 1e-7:
        raise ValueError("Degenerate proposal")
    v = proposal / size
    if reflect:
        u = original / np.linalg.norm(original)
        v = 2 * (u @ v) * u - v
    return v


def hint(p, proposal, reflect):
    def edge(key):
        a, b = p.edge(key), proposal.edge(key)
        v = direction(a.pts[-1] - a.pts[0], b.pts[-1] - b.pts[0], reflect)
        return SimpleNamespace(pts=(np.zeros(2), v))

    return SimpleNamespace(edge=edge)


def start(p, ops, at):
    """Same absolute motion variables as Turn. Only the first derivatives differ."""
    steps = []
    for _ in range(5):
        try:
            step = turn.propose(p, ops, True, at)
        except ArithmeticError:
            return {"status": "unknown", "steps": steps}
        if step is None:
            return {"status": "linear", "steps": steps}
        at = turn.transform(p, step)
        err = max(turn.residual(at, op) for op in ops)
        steps.append({"motion": step, "error": err})
        if err <= 3:
            status = "accepted"
            if turn._degenerate_edges(at, turn.SolverConfig().min_edge_mm, p):
                status = "degenerate"
            elif turn.failures(at) - turn.failures(p):
                status = "cut"
            return {"status": status, "steps": steps}
    return {"status": "iterations", "steps": steps}


def peak(p, q):
    return max(
        float(abs(np.asarray(a.pts) - np.asarray(b.pts)).sum(axis=1).max())
        for name, panel in p.panels.items()
        for a, b in zip(panel.edges, q.panels[name].edges, strict=True)
    )


def measure(p, q, ops, key):
    dist = peak(p, q)
    return {
        "pass": int(
            not turn.failures(q) and all(turn.residual(q, op) <= 3 for op in ops)
        ),
        "peak_um": round(dist * 1000),
        "total_um": round(
            1000
            * sum(
                float(abs(q.panels[n].vertices - a.vertices).sum())
                for n, a in p.panels.items()
            )
        ),
        "receiver_um": round(abs(q.edge(key).length() - p.edge(key).length()) * 1000),
    }


def candidate(p, ops, key, proposal, arm):
    try:
        if arm == "standard":
            r = turn.candidate(p, ops, True)
        elif proposal is None:
            r = {"steps": [], "status": "invalid"}
        else:
            r = start(p, ops, hint(p, proposal, arm == "reflected"))
    except (ValueError, FloatingPointError, ZeroDivisionError):
        r = {"steps": [], "status": "invalid"}
    stats = {"pass": 0, "total_um": 0, "receiver_um": 0, "peak_um": 0}
    if r["status"] == "accepted":
        q = turn.transform(p, r["steps"][-1]["motion"])
        if peak(p, q) > 10.00001 or max(turn.residual(q, o) for o in ops) > 3:
            raise ValueError("Motion or residual limit exceeded")
        stats = measure(p, q, ops, key)
    return {**r, **stats}


def redraw(ctx, layer, i, plan, obj, free, original, aligned, center):
    rules = {"a": aligned, "c": center, "e": free["rules"]["equal"]}
    for codes in rules.values():
        expand(obj, codes)
    tokens = plan["actions"]
    net, x, cls, _, vec, _ = ctx
    img = x[i - 1 : i]
    h, k, v = vectors.encode(
        net, img, vectors.trajectory(tokens)[None], torch.tensor([len(tokens)])
    )
    (base, sides), _, mask = vectors.states(h[0], k[0], v[0], tokens, cls)
    z = vectors.combine(base, sides, "paired")
    idx, nxt, *_ = vectors.links(tokens)
    a = idx[:, :2].flatten()
    edges = (mask.long().cumsum(0) - 1)[torch.stack([a, nxt[a]], 1)]
    kind = k[0].argmax(1)
    controls = 60 * v[0, a, 2:6].sinh()
    top = vectors.topology(vectors.sizes(tokens), edges, len(z))

    def render(codes):
        y, _, goal, _, after, _ = train.corner.predict(
            layer,
            z,
            edges,
            kind[a],
            controls,
            train.corner.labels(codes),
            top,
            "coupled",
        )
        if not all(t.isfinite().all() for t in (y, goal, after)):
            raise ValueError("Nonfinite output")
        d = vectors.redraw(obj, tokens, kind.tolist(), v[0], mask, (y / 120).asinh())
        if d["status"] == "ok" and d["geometry"]["stitches"] != plan["stitches"]:
            raise ValueError("Changed stitch partners")
        return y, d

    y0, *_ = train.corner.predict(
        vec["free"],
        z,
        edges,
        kind[a],
        controls,
        train.corner.labels(rules["e"]),
        top,
        "free",
    )
    if compact(
        vectors.redraw(obj, tokens, kind.tolist(), v[0], mask, (y0 / 120).asinh())
    ) != compact(free["drawing"]):
        raise ValueError("Free coordinates changed")
    _, da = render(rules["a"])
    if compact(da) != compact(original["drawing"]):
        raise ValueError("A reproduction failed")
    _, dc = render(center)
    return dc


def generate(ctx, layer, i, items, sig):
    parent, free, source = items
    if any(
        parent["input"][k] != sig[k]
        for k in ("boundary_geometry", "boundary_energy_plans")
    ):
        raise ValueError("Unpaired case")
    entry = parent["entries"]["a"]
    plan = source["plans"]["joint"]
    obj = entry["drawing"]["geometry"]
    codes = entry["rules"]["a"]
    if obj["stitches"] != plan["stitches"] or codes != free["rules"]["aligned"]:
        raise ValueError("Address mismatch")
    ops = expand(obj, codes)
    if not any(o[0] == "gather" for o in ops):
        return {"reason": "absent"}
    p = model.cross.restore_pair(entry, "a")[1]
    change = request(ops, lambda k: p.edge(k).length())
    if change is None:
        return {"reason": "range"}
    j, y, value = change
    original = ops[j]
    key = tuple(original[2])
    edited = codes.copy()
    edited[j] = [*codes[j][:2], value]
    model.validate(codes, edited)
    commands = expand(obj, edited)
    initial = measure(p, p, ops, key)
    unedited = measure(p, p, commands, key)
    d = redraw(
        ctx, layer, i, plan, free["drawing"]["geometry"], free, entry, codes, edited
    )
    q = (
        parse_output(compact(d["geometry"]), "geometry")[0]
        if d["status"] == "ok"
        else None
    )
    return {
        "reason": "active",
        "initial": initial["pass"],
        "unchanged": unedited["pass"],
        "index": j,
        "receiver": y,
        "before": original[3],
        "after": value,
        "proposal": d,
        "unbounded": measure(p, q, commands, key) if q is not None else None,
        "results": {k: candidate(p, commands, key, q, k) for k in ARMS},
    }


def tables(rows):
    pop = [r for r in rows if r["reason"] == "active"]
    clean = [r for r in pop if r["initial"]]
    coverage = {
        "n": len(rows),
        "absent": sum(r["reason"] == "absent" for r in rows),
        "range": sum(r["reason"] == "range" for r in rows),
        "active": len(pop),
        "clean": len(clean),
        "up": sum(r["after"] > r["before"] for r in pop),
    }
    out = []
    for group, sub in (("active", pop), ("clean", clean)):
        for k in ARMS:
            seq = [r["results"][k] for r in sub]
            base = [r["results"]["standard"] for r in sub]
            ok = [s for s in seq if s["pass"]]
            change = [s["pass"] - b["pass"] for s, b in zip(seq, base, strict=True)]
            out.append(
                {
                    "group": group,
                    "arm": k,
                    "n": len(seq),
                    "unchanged": sum(r["unchanged"] for r in sub),
                    "success": len(ok),
                    "gain": change.count(1),
                    "loss": change.count(-1),
                    "calls": sum(
                        len(s["steps"]) + int(s["status"] in ("linear", "unknown"))
                        for s in seq
                    ),
                    "first_linear": sum(
                        s["status"] == "linear" and not s["steps"] for s in seq
                    ),
                    **{f: sum(s["status"] == f for s in seq) for f in STOP},
                    "peak_um": max((s["peak_um"] for s in seq), default=0),
                    "sum_motion_um": sum(s["total_um"] for s in ok),
                    "sum_receiver_um": sum(s["receiver_um"] for s in ok),
                    "within_receiver": sum(s["receiver_um"] <= 3000 for s in ok),
                }
            )
        seq = [r["unbounded"] for r in sub if r["unbounded"]]
        coverage.update(
            {
                group + "_raw": sum(s["pass"] for s in seq),
                group + "_within": sum(
                    s["pass"] and s["peak_um"] <= 10000 for s in seq
                ),
                group + "_missing": len(sub) - len(seq),
            }
        )
    a, b, _, x, y, z = out
    coverage["advance"] = int(
        y["success"] >= x["success"] + 5
        and y["success"] > z["success"]
        and b["success"] >= a["success"]
    )
    return {"direction_edits.csv": out, "direction_coverage.csv": [coverage]}


@torch.no_grad()
def run(
    features,
    data,
    serial,
    plain,
    relations,
    fit,
    prior_dir,
    trained,
    root,
    paired,
    full,
    published,
):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    weights = [
        digest(p / "done.json") for p in (plain, relations, fit, prior_dir, trained)
    ]
    orig = read(root / prior.STUDY / "protocol.json")
    if (
        orig["code"] != digest(Path(prior.__file__))
        or orig["weights"] != weights
        or orig["fit"] != digest(root / train.STUDY / "full/done.json")
        or orig["paired"] != digest(paired / "paired.json")
        or orig["helpers"] != signature(orig["helpers"])
    ):
        raise ValueError("S349 geometry drift")
    tag = {
        "code": digest(Path(__file__)),
        "spec": digest(SPEC),
        "archives": ARCHIVES,
        "parent": digest(root / prior.STUDY / "protocol.json"),
        "paired": orig["paired"],
        "weights": weights,
        "helpers": signature(
            (
                "free_boundary_lengths",
                "guard_cut_geometry",
                "shared_lengths",
                "minimum_seam_radius",
                "solve_local_seam_graph",
            )
        ),
        "modules": [
            digest(Path(k.__file__))
            for k in (store, train, train.corner, prior.prior, model, model.cross, turn)
        ],
    }
    ctx = prior.prior.model.context(
        features, data, serial, plain, relations, fit, prior_dir, trained, paired
    )
    layer = train.load(root, prior_dir)["coupled"]
    if full:
        store.old.base.check(root / STUDY, "first")
    store.stage(
        root,
        STUDY,
        tag,
        full,
        published,
        lambda i, items, sig: generate(ctx, layer, i, items, sig),
        tables,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in (
        "features",
        "data",
        "serial",
        "plain",
        "relations",
        "fit",
        "prior_dir",
        "trained",
        "root",
        "paired",
    ):
        p.add_argument(name, type=Path)
    p.add_argument("--full", action="store_true")
    p.add_argument("--published", action="store_true")
    run(**vars(p.parse_args()))
