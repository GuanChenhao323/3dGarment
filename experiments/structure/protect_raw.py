"""Protect initially satisfied requests from both readers while minimizing rollback."""

import argparse
from hashlib import sha256
from pathlib import Path

import numpy as np
from paired_endpoint import PLAN, cohort, locked
from predict_stitch_program import collect, digest, read, record_json

from experiments.structure import connected_correction as prior
from experiments.structure import exchange_primary as parent
from sewable.check import runner

src = prior.src
proj = prior.proj
base = prior.base
writer = prior.writer
ARMS = prior.ARMS
SPEC = Path("docs/protect-raw.md")
STUDY = "protect_raw"
ARCHIVES = {
    parent.STUDY: "e4f5e47c4ff9724cab158ee98d4da0b3aa2999b651344070c55ff1d8f957de13",
    proj.STUDY: src.BLIND,
}
READERS = ("emitted", "procedure")
MODES = ("group", "least")


def losses(p, z, ops):
    before = proj.errors(p, ops) <= 3
    after = proj.errors(z, ops) <= 3
    return (
        set(np.flatnonzero(before).tolist()),
        set(np.flatnonzero(before & ~after).tolist()),
        bool(after.all()),
    )


def choose(p, z, primary, aux):
    if [src.pair(*o[1:3]) for o in primary] != [src.pair(*o[1:3]) for o in aux]:
        raise ValueError("Operands drift")
    a, x, own = losses(p, z, primary)
    b, y, _ = losses(p, z, aux)
    hit = bool(y) and not own
    out = {
        "own": int(own),
        "trigger": int(hit),
        "alerts": sorted(y),
        "existing": sorted(x),
    }
    if not hit:
        return out
    cost = proj.travel(p, z)
    scopes = [
        {(n, int(i)) for r in o[1:3] for n, i in proj.vertices(p, r)} & cost.keys()
        for o in primary
    ]
    group = prior.mask(scopes, x | y)[0]
    bad = proj.limits(z, p, primary, scopes, a) + proj.limits(z, p, aux, scopes, b)
    least = proj.minimum(cost, bad)
    if sum(cost[k] for k in least) > sum(cost[k] for k in group) + 1e-6:
        raise ValueError("Dominated minimum")
    for method, remove in zip(MODES, (group, least), strict=True):
        keep = set(cost) - remove
        q = proj.restore(p, z, keep)
        if any(losses(p, q, t)[1] for t in (primary, aux)):
            raise ValueError("Protected request failed")
        veto = proj.veto(q, p)
        out[method] = {
            "keep": sorted(keep) if not veto else [],
            "veto": veto,
            "removed": sorted(remove),
            "rollback": sum(cost[k] for k in sorted(cost if veto else remove)),
        }
    return out


def apply(text, item, records):
    v = records[0]["methods"]
    if "invalid" in item:
        if v:
            raise ValueError("Rejection changed")
        return None
    p = base.parse_output(text, "program")[0]
    states = {k: base.reconstruct(p, item["variants"], k) for k in READERS}
    out = {}
    for k, other in (READERS, READERS[::-1]):
        q, ops = states[k]
        z = proj.restore(p, q, {tuple(i) for i in v[k]["keep"]})
        if bool(proj.travel(q, z)) != bool(v[k]["changed"]):
            raise ValueError("Different initial choice")
        out[k] = choose(p, z, ops, states[other][1])
    return out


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
        "sources": [
            digest(Path(mod.__file__))
            for mod in (prior, proj, src, prior.audit, parent)
        ],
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
            records = [base.archive(path, index, i) for path, index in arc]
            key = f"case_{i:03d}.json"
            sig = [index[key] for _, index in arc]
            if records[1]["input"] != idx[key] or records[0]["input"][2] != sig[1]:
                raise ValueError("Stale parents")
            methods = apply(texts["program"][i - 1], r["drawings"]["program"], records)
            rows.append({"rank": i, "input": sig, "methods": methods})
            if i % 25 == 0:
                print(i, flush=True)
        writer.save(out, part, rows, published)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ("val", "adr", "root"):
        cli.add_argument(name, type=Path)
    cli.add_argument("--published", action="store_true")
    run(**vars(cli.parse_args()))
