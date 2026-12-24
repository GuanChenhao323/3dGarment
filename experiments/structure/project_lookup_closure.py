"""Project archived Local and Fixed drawings without access to evaluation targets."""

import argparse
import json
from pathlib import Path

from experiments.structure import closure_lookup_location as lookup
from sewable.gen.stitch_program import compact

screen = lookup.screen
src = screen.src
old = src.old
model = src.model
SPEC = Path("docs/projected-lookup.md")
STUDY = "project_lookup_closure"
ARCHIVES = {
    src.STUDY: "ec37ec4ea6ed65798c75d069d37cb58c9b9ee64f01fafdbf38d2f1da2ccd3d55",
    **src.ARCHIVES,
    lookup.STUDY
    + "/drawings": "35a3a84c3416875d6ff7cfed43f20e3ab4b47bb8b63c1e58efb071b593f0f8a8",
    "neutral_lookup": lookup.ARCHIVES["neutral_lookup"],
}


def inputs(saved, drawings, commands, sig, plan):
    if drawings["input"] != [plan, sig[2], sig[1], sig[5]] or commands["input"][:2] != [
        plan,
        sig[2],
    ]:
        raise ValueError("Unpaired commands")
    policies = lookup.commands(saved["predicted"]["rules"], commands["rules"])
    requests = {}
    for k in lookup.CONTROLS:
        d = drawings["drawings"][k]
        if drawings["same"][k] != int(policies[k] == policies["predicted"]):
            raise ValueError("Changed policy identity")
        for j in ("predicted", "equal"):
            if policies[k] == policies[j] and d != saved[j]["drawing"]:
                raise ValueError("Drawing drift")
        requests[k] = (d, policies[k])
    return requests


def project(items, sig, pilot=False, receipt=None):
    saved = screen.reconstruct(items[:4], sig[:4])
    requests = inputs(saved, items[4], items[5], sig, items[2]["input"])
    new, note = src.fill(requests, saved, pilot, receipt)
    return {**saved, **new}, note


def protocol(out, stamp, published):
    if not published:
        out.mkdir(exist_ok=True)
        old.record_json(out / "protocol.json", stamp)
    if old.read(out / "protocol.json") != stamp:
        raise ValueError("Stale protocol")
    return old.digest(out / "protocol.json")


def stream(root, archives):
    arc = [(root / k, old.bind(root / k, h)) for k, h in archives.items()]
    for i in range(1, 501):
        sig = [idx[f"case_{i:03d}.json"] for _, idx in arc]
        yield i, sig, [old.checked(p, f, i) for p, f in arc]


def resume(out, source, i, sig, published):
    path = out / f"case_{i:03d}.json"
    if not path.exists() and not published:
        return None
    z = old.read(path)
    if z["source"] != source or z["rank"] != i or z["input"] != sig:
        raise ValueError("Stale row")
    return z


def checkpoint(out, source, rows, published):
    i = len(rows)
    if not published:
        old.record_json(
            out / f"case_{i:03d}.json",
            json.loads(compact({"source": source, **rows[-1]})),
        )
    if i == 8:
        model.save(out, "first", rows, published)
    if i % 25 == 0:
        print(i, flush=True)


def run(root, published):
    old.private(root)
    out = root / STUDY
    stamp = {
        "code": old.digest(Path(__file__)),
        "spec": old.digest(SPEC),
        "archives": ARCHIVES,
        "modules": [
            old.digest(Path(m.__file__))
            for m in (src, screen, lookup, model, src.radius)
        ],
        "helpers": model.signature(
            (
                "predict_receiver",
                "free_pair_readout",
                "run_free_boundary",
                "free_boundary_lengths",
                "shared_lengths",
                "draw_structural_closure",
            )
        ),
    }
    source = protocol(out, stamp, published)
    rows = []
    for i, sig, items in stream(root, ARCHIVES):
        receipt = resume(out, source, i, sig, published)
        _, note = project(items, sig, i <= 8 and not published, receipt)
        rows.append({"rank": i, "input": sig, **note})
        checkpoint(out, source, rows, published)
    model.save(out, "all", rows, published)
    print("unique projections", sum(len(r["new"]) for r in rows), flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root", type=Path)
    cli.add_argument("--published", action="store_true")
    run(**vars(cli.parse_args()))
