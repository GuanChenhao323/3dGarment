"""Apply the protected selector to archived Geometry answers with a second image pass."""

import argparse
from pathlib import Path

from continue_generated_geometry import check, prefix
from paired_endpoint import locked
from paired_program_peers import solve
from predict_stitch_program import digest, read, record_json
from project_continued_roles import ANSWERS

from experiments.structure import protect_raw as old
from sewable.check import runner

base = old.base
SPEC = Path("docs/protection-transfer.md")
STUDY = "protection_transfer"
READERS = ("continued", "procedure")


def inputs(bridge):
    a = locked(bridge / "all.json", ANSWERS)
    if a["protocol"] != digest(bridge / "protocol.json") or len(a["files"]) != 500:
        raise ValueError("Wrong continuation archive")
    return a


def response(bridge, a, i):
    key = f"case_{i:03d}.json"
    r = locked(bridge / key, a["files"][key])
    if r["rank"] != i or r["protocol"] != a["protocol"]:
        raise ValueError("Wrong answer")
    return r["response"]


def combine(text, item, data):
    check(text, data)
    if "invalid" in item:
        if data["status"] != "generation_rejected":
            raise ValueError("Changed rejection")
        return None
    if data["status"] != "complete":
        raise ValueError("Incomplete suffix")
    full = prefix(text) + data["suffix"]
    p, ops, reason = base.parse_output(full, "program")
    if (
        reason
        or ops is None
        or base.compact(p.to_json())
        != base.compact(base.parse_output(text, "geometry")[0].to_json())
    ):
        raise ValueError("Changed drawing")
    return full, p, ops


def select(p, q, ops, aux):
    c = old.parent.select(p, q, ops, aux)
    z = old.proj.restore(p, q, {tuple(i) for i in c["keep"]})
    r = old.choose(p, z, ops, aux)
    return {"connected": c, "protection": r}


def apply(text, item, data):
    case = combine(text, item, data)
    if case is None:
        return None
    _, p, ops = case
    v = solve(p, ops)
    q, cmd = base.reconstruct(p, {"continued": v}, "continued")
    b, aux = base.reconstruct(p, item["variants"], "procedure")
    return {
        "projection": v,
        "continued": select(p, q, cmd, aux),
        "procedure": select(p, b, aux, cmd),
    }


def run(val, adr, bridge, root, published):
    base.private(root)
    a = inputs(bridge)
    cases, texts, seal = base.answers(val.parent / "paired", val, False)
    draw = adr / "inputs/generated"
    script, h = base.SOURCES["draw8"]
    if seal != base.DEVELOPMENT or digest(draw / "all/done.json") != h:
        raise ValueError("Unsealed generation")
    _, idx = base.inputs(draw, "all", script)
    stamp = {
        "spec": digest(SPEC),
        "code": digest(Path(__file__)),
        "answers": ANSWERS,
        "draw": h,
        "validation": seal,
        "sources": [
            digest(Path(mod.__file__))
            for mod in (old, old.parent, old.prior, old.src, old.proj, base, runner)
        ],
        "helpers": base.signature(
            (
                "paired_program_peers",
                "continue_generated_geometry",
                "project_stitch_addresses",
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
        raise ValueError("Changed protocol")
    for part, n in (("first", 8), ("all", 500)):
        rows = []
        for i in range(1, n + 1):
            d = base.archive(draw, idx, i)
            if d["design"] != cases[i - 1]["design_id"]:
                raise ValueError("Wrong design")
            key = f"case_{i:03d}.json"
            plan = apply(
                texts["geometry"][i - 1],
                d["drawings"]["geometry"],
                response(bridge, a, i),
            )
            rows.append({"rank": i, "input": [idx[key], a["files"][key]], "plan": plan})
            if i % 25 == 0:
                print(i, flush=True)
        if n == 500 and sum(x["plan"] is None for x in rows) != 26:
            raise ValueError("Wrong rejection count")
        old.writer.save(out, part, rows, published)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ("val", "adr", "bridge", "root"):
        cli.add_argument(name, type=Path)
    cli.add_argument("--published", action="store_true")
    run(**vars(cli.parse_args()))
