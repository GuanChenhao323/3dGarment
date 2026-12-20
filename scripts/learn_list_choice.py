"""Fit single-output selectors after the independent training lists have been sealed."""

import json
from pathlib import Path

import torch
from audit_stitch_novelty import records
from choice_evidence import MODES, describe, fit
from compare_vertex_transfer import inputs
from direct_gather_mode import finish
from draw_port_stream import checked
from fit_shadow_planner import SPEC, parser, retrieve
from fit_shadow_planner import inputs as shadow
from predict_stitch_program import digest, read, record_json
from propose_bundle_graphs import Search
from score_anonymous_beam import shape
from score_prefix_beam import compare
from seam_fragments import signature
from stitch_topology import structure

from sewable.gen.train import target_of

PILOT = "0f4997cc3553357202a34a95d884adc3b88e5df97d7726efcc5357be284225e6"
MODEL = "f6642dfcbf59d5add6d1e6300909c48ad254fcf845df3dc53f20bf6494d48ae4"


def stats(labels):
    n = len(labels)
    return {
        "n": n,
        "full": sum(len(t) == 4 for t in labels),
        "no_candidate": sum(not t for t in labels),
        "mixed": sum(0 < sum(t) < len(t) for t in labels),
        "all_pass": sum(bool(t) and all(t) for t in labels),
        "unavailable": sum(not any(t) for t in labels),
        **{f"rank_{j + 1}": sum(len(t) > j and t[j] for t in labels) for j in range(4)},
    }


def prepare(features, data, serial, root, paired, small):
    x, _, folder, m = shadow(features, data, serial, paired, root, small)
    lists = folder / "lists"
    a, files = inputs(lists, "all", "propose_shadow_lists")
    if (
        a["model"] != digest(folder / "model/done.json")
        or len(files) != m["k"]
        or any(digest(lists / k) != v for k, v in files.items())
    ):
        raise ValueError("Incomplete training predictions")
    if not small:
        _, idx = inputs(lists, "first", "propose_shadow_lists")
        if (
            a["model"] != MODEL
            or digest(lists / "first/done.json") != PILOT
            or any(files[k] != v for k, v in idx.items())
        ):
            raise ValueError("Pilot or training model drift")
    model, keys, vocab = retrieve(x, folder, m)
    z = model.net(x[m["n"] :]).numpy()
    dec = Search(keys, vocab)
    # Check the complete image manifest before reading targets.
    path = paired / "geometry.train.jsonl"
    if digest(path) != read(paired / "paired.json")["train"]["geometry"]["sha256"]:
        raise ValueError("Incorrect target archive")
    meta = {
        "code_name": Path(__file__).name,
        "code": digest(Path(__file__)),
        "spec": digest(SPEC),
        "paired": m["paired"],
        "model": a["model"],
        "lists": digest(lists / "all/done.json"),
        "helpers": {
            **a["helpers"],
            **signature(
                (
                    "choice_evidence",
                    "propose_shadow_lists",
                    "audit_stitch_novelty",
                    "score_anonymous_beam",
                    "score_prefix_beam",
                    "stitch_topology",
                    "audit_sewn_order",
                )
            ),
        },
    }
    return m, meta, folder, lists, files, dec, z, path


@torch.no_grad()
def run(features, data, serial, plain, root, paired, small, first, verify):
    m, meta, folder, lists, files, dec, z, path = prepare(
        features, data, serial, root, paired, small
    )
    out = folder / "choice"
    out.mkdir(exist_ok=True)
    if verify:
        if read(out / "protocol.json") != meta:
            raise ValueError("Changed label audit")
    else:
        record_json(out / "protocol.json", meta)
    n = 16 if first else m["k"]
    examples = []
    labels = []
    seen = set()
    for i, item in enumerate(records(path), 1):
        if i > m["n"] + n:
            break
        if item["split"] != "train" or item["design_id"] in seen:
            raise ValueError("Training population invalid")
        seen.add(item["design_id"])
        if i <= m["n"]:
            continue
        j = i - m["n"]
        v = checked(lists, files, j)
        if v["train_rank"] != i:
            raise ValueError("Training identity changed")
        cs = v["candidates"]
        summary = describe(dec, z[j - 1], cs)
        target = structure(json.loads(target_of(item)))
        y = [int(compare(shape(c["actions"]), target)["oriented"]) for c in cs]
        examples.append((summary, y))
        labels.append(y)
    if len(labels) != n:
        raise ValueError("Lost training example")
    if not first and read(out / "pilot.json") != labels[:16]:
        raise ValueError("Pilot changed")
    if first:
        record_json(out / "pilot.json", labels)
        print("pilot checked", len(labels), flush=True)
        return
    totals = stats(labels)
    if totals["mixed"] + totals["all_pass"] + totals["unavailable"] != n:
        raise ValueError("Support drift")
    result = {"labels": labels, "support": totals}
    if not small:
        result["rules"] = {mode: fit(examples, mode) for mode in MODES}
    name = "fit.json"
    if verify:
        _, idx = inputs(out, "all", Path(__file__).stem)
        if read(out / name) != result or idx[name] != digest(out / name):
            raise ValueError("Fit replay drift")
    else:
        record_json(out / name, result)
        finish(out, "all", {name: digest(out / name)})
    print(totals, flush=True)
    print("selector", digest(out / "all/done.json"), flush=True)


if __name__ == "__main__":
    p = parser()
    p.add_argument("--first", action="store_true")
    p.add_argument("--verify", action="store_true")
    run(**vars(p.parse_args()))
