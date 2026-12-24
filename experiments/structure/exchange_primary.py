"""Replay the connected selector on identical Program drawings with both roles exchanged."""

import argparse
from hashlib import sha256
from pathlib import Path

from paired_endpoint import PLAN, cohort, locked
from predict_stitch_program import collect, digest, read, record_json

from experiments.structure import connected_correction as prior
from sewable.check import runner

src = prior.src
proj = prior.proj
base = prior.base
writer = prior.writer
ARMS = prior.ARMS
SPEC = Path("docs/exchange-primary.md")
STUDY = "exchange_primary"
ARCHIVES = {
    prior.STUDY: "765e7e678873765616fea4428b12f3d82a3da938ba079d1b7b919b064e0952f4",
    **prior.ARCHIVES,
}


def select(p, q, ops, aux):
    if [src.pair(*o[1:3]) for o in ops] != [src.pair(*o[1:3]) for o in aux]:
        raise ValueError("Different instructions addresses")
    pick = proj.select(p, q, ops)
    own = pick["after"] == len(ops)
    u = pick["minimum"]
    z = proj.restore(p, q, set() if u["veto"] else set(u["selected"]))
    opinion = src.decide(
        own, "" if own else proj.veto(q, p), *(proj.errors(y, aux) for y in (p, q, z))
    )
    if opinion["cut"] or not opinion["advice"]:
        v = {
            "source": "minimum" if opinion["cut"] else "projected",
            "extra": 0,
            "guard": "",
        }
        final = z if opinion["cut"] else q
    else:
        mix, trig = prior.combine(p, q, z, ops, aux)
        guard = proj.veto(mix, p)
        v = {
            "extra": 1,
            "selected": sorted(proj.travel(p, mix)),
            "triggers": trig,
            "guard": guard,
            "source": "projected"
            if guard
            else "minimum"
            if not proj.travel(mix, z)
            else "mixed",
        }
        final = q if guard else mix
    return {
        "pick": pick,
        "opinion": opinion,
        "choice": v,
        "keep": sorted(proj.travel(p, final)),
        "changed": int(bool(proj.travel(q, final))),
    }


def validate(p, q, x, c, d, r):
    if base.compact([x["pick"], x["opinion"], x["choice"]]) != base.compact([r, d, c]):
        raise ValueError("Different selection")
    if c["source"] == "projected":
        keys = sorted(proj.travel(p, q))
    elif c["source"] == "minimum":
        keys = [] if r["minimum"]["veto"] else r["minimum"]["selected"]
    else:
        keys = c["selected"]
    if base.compact(x["keep"]) != base.compact(keys):
        raise ValueError("Different coordinates")


def apply(text, item, archives):
    c, d, r = [t["arms"]["program"] for t in archives]
    if "invalid" in item:
        if any((c, d, r)):
            raise ValueError("Different rejection")
        return None
    p = base.parse_output(text, "program")[0]
    q, ops = base.reconstruct(p, item["variants"], "emitted")
    z, aux = base.reconstruct(p, item["variants"], "procedure")
    a = select(p, q, ops, aux)
    validate(p, q, a, c, d, r)
    return {"emitted": a, "procedure": select(p, z, aux, ops)}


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
            digest(Path(mod.__file__)) for mod in (prior, proj, src, prior.audit)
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
            if (
                records[2]["input"] != idx[key]
                or records[1]["input"] != sig[2]
                or records[0]["input"] != sig[1:]
            ):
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
