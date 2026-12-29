"""Execute sealed crossed readers, reusing identical draws and declarations."""

import argparse
from pathlib import Path

from predict_stitch_program import digest, read

from experiments.structure import predict_cross_reader as blind
from sewable.gen.stitch_program import compact

STUDY = "cross_reader_execute"
store = blind.store


def execute(i, items, sig):
    proposal, *sources = items
    if proposal["input"] != {k: sig[k] for k in blind.ARCHIVES}:
        raise ValueError("Different source")
    records = blind.entries(sources, sig)
    out = {}
    computed = 0
    known = {}
    for arm, (_, entry) in records.items():
        if entry is not None and entry["drawing"]["status"] == "ok":
            cache = known.setdefault(
                compact(entry["drawing"]), {"rules": {}, "solutions": {}}
            )
            for key in cache:
                for k, v in entry[key].items():
                    cache[key][arm + "_" + k] = v
    for arm, (_, entry) in records.items():
        row = proposal["outputs"][arm]
        if "rejection" in row:
            if entry is not None and entry["drawing"]["status"] == "ok":
                raise ValueError("Unexpected rejection")
            out[arm] = row
            continue
        d = entry["drawing"]
        cache = known[compact(d)]
        result = blind.exe.legacy.transfer(d, cache, row["rules"])
        for key in cache:
            for k, v in result[key].items():
                cache[key][arm + "_transfer_" + k] = v
        for k in ("mode", "image") if arm == "height" else ("mode",):
            original = entry["solutions"][
                arm + ("_mode" if k == "mode" else "_predicted")
            ]
            if result["solutions"][k] != original:
                raise ValueError("Projection replay drift")
        computed += result["computed"]
        out[arm] = result
    if i <= 8 or i % 25 == 0:
        print("solved", i, computed, flush=True)
    return {"outputs": out, "computed": computed}


def run(root, archive, full, published):
    src = read(root / blind.STUDY / "protocol.json")
    if src["code"] != digest(Path(blind.__file__)) or src["spec"] != digest(blind.SPEC):
        raise ValueError("Changed prediction")
    tag = {
        "archives": {blind.STUDY: archive, **blind.ARCHIVES},
        "code": digest(Path(__file__)),
        "spec": src["spec"],
        "paired": src["paired"],
        "reader": src["code"],
        "helpers": blind.dec.signature(
            (
                "transfer_typed_links",
                "project_neutral_joint",
                "draw_conditional_links",
                "solve_local_seam_graph",
                "free_pair_readout",
            )
        ),
    }
    store.stage(root, STUDY, tag, full, published, execute)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("archive")
    p.add_argument("--full", action="store_true")
    p.add_argument("--published", action="store_true")
    run(**vars(p.parse_args()))
