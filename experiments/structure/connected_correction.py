"""Apply auxiliary rollback only at changed vertices reachable from rescued requests."""

import argparse
from hashlib import sha256
from pathlib import Path

import numpy as np
from paired_endpoint import PLAN, cohort, locked
from predict_stitch_program import collect, digest, read, record_json

from experiments.structure import advice_neighbors as audit
from experiments.structure import second_estimate as src
from sewable.check import runner

SPEC = Path("docs/connected-correction.md")
STUDY = "connected_correction"
ARCHIVES = {
    src.STUDY: "bf87d35a4369c6ff7ee99f2dc3feb970771c1cb2a4d4590be4e805cfed4634f5",
    src.src.STUDY: src.BLIND,
}
ARMS = src.ARMS
proj = src.src
base = src.base
writer = src.writer


def mask(scopes, triggers):
    if not triggers:
        raise ValueError("Missing trigger")
    groups = audit.partition(scopes, triggers)
    take = [k != "separate" for k in groups]
    chosen = set().union(*(v for v, t in zip(scopes, take, strict=True) if t))
    if any(
        (s - chosen if t else s & chosen) for s, t in zip(scopes, take, strict=True)
    ):
        raise ValueError("Inconsistent endpoints")
    return chosen, take


def combine(p, q, z, ops, aux):
    moved = proj.travel(q, z).keys()
    scopes = [
        {(k, int(i)) for r in o[1:3] for k, i in proj.vertices(p, r)} & moved
        for o in ops
    ]
    a, b, c = [proj.errors(y, aux) for y in (p, q, z)]
    trig = set(np.flatnonzero((a <= 3) & (b > 3) & (c <= 3)).tolist())
    chosen, take = mask(scopes, trig)
    out = q.copy()
    proj.place(out, q, z, dict.fromkeys(chosen, 1))
    if base.displacement(p, out) > 10.00001:
        raise ValueError("Budget exceeded")
    for cmd in (ops, aux):
        expected = np.where(take, proj.errors(z, cmd), proj.errors(q, cmd))
        actual = proj.errors(out, cmd)
        if (
            not np.array_equal(actual <= 3, expected <= 3)
            or np.max(abs(actual - expected)) > 1e-7
        ):
            raise ValueError("Neighbor residual changed")
    return out, sorted(trig)


def apply(text, arm, item, opinion, pick):
    if opinion is None:
        if pick or "invalid" not in item:
            raise ValueError("Rejection changed")
        return None
    if opinion["cut"] or not opinion["advice"]:
        return {
            "source": "minimum" if opinion["cut"] else "projected",
            "extra": 0,
            "guard": "",
        }
    if opinion != src.apply(text, arm, item, pick):
        raise ValueError("Auxiliary estimate drift")
    p = base.parse_output(text, arm)[0]
    q, ops = base.reconstruct(p, item["variants"], ARMS[arm])
    _, aux = base.reconstruct(p, item["variants"], src.AUX[arm])
    u = pick["minimum"]
    z = proj.restore(p, q, set() if u["veto"] else {tuple(k) for k in u["selected"]})
    mix, trig = combine(p, q, z, ops, aux)
    guard = proj.veto(mix, p)
    selected = sorted(proj.travel(p, mix))
    replay = proj.restore(p, q, set(selected))
    if proj.travel(replay, mix):
        raise ValueError("Invalid mixed position")
    return {
        "extra": 1,
        "selected": selected,
        "triggers": trig,
        "guard": guard,
        "source": "projected"
        if guard
        else "minimum"
        if not proj.travel(mix, z)
        else "mixed",
    }


def run(val, adr, root, published):
    base.private(root)
    seal = locked(val / "graded.json", base.DEVELOPMENT)
    plan = locked(val / "plan.json", PLAN)
    data = locked(val / "inputs.json", plan["inputs"])
    cohort(data, "val", 500)
    proof = locked(val / "grade/protocol.json", seal["protocol"])
    texts = {}
    for j, k in enumerate(ARMS):
        spec, t = collect(val, k, data)
        if (
            spec != proof[k]
            or sha256(base.compact(t).encode()).hexdigest() != proof["texts"][j]
        ):
            raise ValueError("Wrong generator")
        texts[k] = t
    draw = adr / "inputs/generated"
    script, h = base.SOURCES["draw8"]
    if digest(draw / "all/done.json") != h:
        raise ValueError("Different projection")
    _, idx = base.inputs(draw, "all", script)
    arc = [(root / k, src.bind(root / k, d)) for k, d in ARCHIVES.items()]
    stamp = {
        "archives": ARCHIVES,
        "sources": [digest(Path(mod.__file__)) for mod in (audit, proj, src)],
        "code": digest(Path(__file__)),
        "spec": digest(SPEC),
        "draw": h,
        "validation": base.DEVELOPMENT,
        "checker": digest(Path(runner.__file__)),
        "helpers": base.signature(
            (
                "paired8_transfer",
                "paired_endpoint",
                "predict_stitch_program",
                "grade_stitch_addresses",
                "solve_local_seam_graph",
                "score_stitch_program",
            )
        ),
    }
    out = root / STUDY
    if not published:
        out.mkdir(exist_ok=True)
        record_json(out / "protocol.json", stamp)
    if read(out / "protocol.json") != stamp:
        raise ValueError("Changed experiment")
    for part, n in (("first", 8), ("all", 500)):
        rows = []
        for i in range(1, n + 1):
            r = base.archive(draw, idx, i)
            if r["design"] != data["cases"][i - 1]["design_id"]:
                raise ValueError("Wrong input")
            a, b = [base.archive(path, index, i) for path, index in arc]
            key = f"case_{i:03d}.json"
            sig = [index[key] for _, index in arc]
            if b["input"] != idx[key] or a["input"] != sig[1]:
                raise ValueError("Stale parents")
            arms = {
                k: apply(
                    texts[k][i - 1], k, r["drawings"][k], a["arms"][k], b["arms"][k]
                )
                for k in ARMS
            }
            rows.append({"rank": i, "input": sig, "arms": arms})
            if i % 25 == 0:
                print(i, flush=True)
        writer.save(out, part, rows, published)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ("val", "adr", "root"):
        cli.add_argument(name, type=Path)
    cli.add_argument("--published", action="store_true")
    run(**vars(cli.parse_args()))
