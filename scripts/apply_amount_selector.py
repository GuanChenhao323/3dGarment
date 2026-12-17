"""Choose and project only numerical fields of a frozen image-generated program."""

import argparse
from pathlib import Path

import torch
from compare_vertex_transfer import inputs
from decode_boundary_bundles import Decoder
from draw_port_stream import checked
from exchange_programs import ORIGINAL
from marginal_draw import seal
from plan_conditional_links import PILOT, private
from predict_stitch_program import digest, read
from program_capacity import labels
from read_bundle_roles import named_keys
from seam_fragments import signature
from train_amount_selector import (
    ARMS,
    POLICIES,
    Predictor,
    backbone,
    prior,
    protocol,
    select,
)
from transfer_typed_links import transfer

FROZEN = "38e0e406ce83b0d32697c935af435df758d33d3d350c087a23ce65e40b5a8623"
INPUTS = {
    "typed_draw": "plan_typed_links",
    "typed_transfer": "transfer_typed_links",
    "draw": "draw_conditional_links",
}


def index(records):
    lookup = {}
    start = 0
    for i, r in enumerate(records):
        key = r["h"], tuple(r["types"]), r["pos"]
        if key in lookup or not 1 < len(r["values"]) <= 15:
            raise ValueError("Wrong dictionary")
        end = start + len(r["values"])
        lookup[key] = (i, start, end)
        start = end
    return lookup


def apply(base, fields, records, scores):
    result = {k: list(base) for k in POLICIES}
    detail = {}
    for i, (r, start, stop) in fields.items():
        a = records[r]
        typ = a["types"][a["pos"]]
        kind = "gather" if typ >= 3 else "ease"
        side = (typ - 1) % 2
        if base[i] != [kind, side, a["values"][a["middle"]]]:
            raise ValueError("Changed median or role")
        evidence = {}
        for k in POLICIES:
            z = a["hits"] if k == "frequency" else scores[k][start:stop].tolist()
            j = select(a, z)
            result[k][i] = [kind, side, a["values"][j]]
            evidence[k] = {"choice": j, "scores": z}
        detail[str(i)] = {"field": r, "evidence": evidence}
    return result, detail


def locate(dec, bank, v, stitches, base, lookup):
    selected = {
        k: choices[j]
        for k, choices, j in zip(dec.keys, dec.vocab, v["picks"], strict=True)
        if j
    }
    tags = named_keys(
        {k: s for k, s in selected.items() if len(k) == 1},
        {k: s for k, s in selected.items() if len(k) == 2},
        stitches,
    )
    fields = {}
    for h, ix, opts in labels(dec, v, bank, stitches):
        old = [base[j] for j in ix]
        if opts.count(old) != 1:
            raise ValueError("Unidentified type vector")
        types = tuple(bank[h][opts.index(old)][0])
        for j in ix:
            _, _, bundle, a, b = tags[j]
            (pos,) = [t for t, (l, r, _) in enumerate(bundle) if (l, r) == (a, b)]
            key = h, types, pos
            if key in lookup:
                fields[j] = lookup[key]
    return fields


@torch.no_grad()
def run(features, data, serial, plain, root, first):
    private(root)
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    _, x, cfg = backbone(features, data, serial, plain, "val")
    src = {k: inputs(root / k, "all", s) for k, s in INPUTS.items()}
    hashes = {k: digest(root / k / "all/done.json") for k in src}
    fit = root / "number_fit"
    folder = fit / "all"
    m = read(folder / "done.json")
    stamp = protocol(data, plain, cfg, root)
    old = src["typed_transfer"][0]
    if not (
        read(fit / "protocol.json") == stamp
        and m["source"] == digest(fit / "protocol.json")
        and hashes["typed_transfer"] == ORIGINAL
        and m["n"] == 10000
        and m["orders"] == cfg["orders"]
        and old["paired"] == cfg["paired"]
        and len(x) == 500
        and stamp["typed"] == FROZEN
        and all(
            digest(root / k / "all/done.json") == h for k, h in old["sources"].items()
        )
    ):
        raise ValueError("Unpaired inputs")
    typed = read(root / "typed_fit/all/done.json")
    keys = list(map(tuple, typed["keys"]))
    vocab = [
        [tuple(map(tuple, v)) if len(k) == 2 else tuple(v) for v in choices]
        for k, choices in zip(keys, typed["vocab"], strict=True)
    ]
    dec = Decoder(keys, vocab)
    records = m["records"]
    lookup = index(records)
    scores = {}
    for arm in ARMS:
        model = Predictor(x.size(1), records)
        file = folder / (arm + ".pt")
        if (
            digest(file) != m["fits"][arm]["hash"]
            or len(m["fits"][arm]["history"]) != 18
        ):
            raise ValueError("Changed fit")
        model.load_state_dict(torch.load(file, map_location="cpu", weights_only=True))
        if not torch.equal(model.offset, prior(records)):
            raise ValueError("Wrong prior")
        model.eval()
        scores[arm] = torch.cat([model(z) for z in x.split(16)]).numpy()
    meta = {
        "code": digest(Path(__file__)),
        "code_name": Path(__file__).name,
        "fit": digest(folder / "done.json"),
        "sources": hashes,
        "paired": cfg["paired"],
        "plan": stamp["plan"],
        "helpers": {
            **old["helpers"],
            **stamp["helpers"],
            **signature(
                (
                    *INPUTS.values(),
                    "train_amount_selector",
                    "program_capacity",
                    "marginal_draw",
                    "predict_receiver",
                )
            ),
        },
    }
    rows = []
    calls = 0
    visits = 0
    for i in PILOT if first else range(1, 501):
        name = f"case_{i:03d}.json"
        sig = {k: f[name] for k, (_, f) in src.items()}
        raw, median, b = [checked(root / k, f, i) for k, (_, f) in src.items()]
        if (
            median["input"]["typed_draw"] != sig["typed_draw"]
            or median["input"]["draw"] != sig["draw"]
            or raw["input"] != b["input"]
        ):
            raise ValueError("Changed order")
        d = b["drawings"][b["owners"]["joint"]]["free"]["drawing"]
        if d["status"] != "ok":
            raise ValueError("Changed input status")
        base = median["rules"]["typed"]
        fields = locate(
            dec,
            typed["bank"],
            raw["plans"]["joint"],
            d["geometry"]["stitches"],
            base,
            lookup,
        )
        rules, detail = apply(
            base, fields, records, {k: v[i - 1] for k, v in scores.items()}
        )
        result = transfer(d, median, rules)
        rows.append({"rank": i, "input": sig, "detail": detail, **result})
        visits += len(detail)
        calls += result["computed"]
        if i % 25 == 0:
            print("projected", i, visits, calls, flush=True)
    seal(root / "number_projection", meta, rows, first)
    print("sealed", len(rows), visits, calls)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("features", "data", "serial", "plain", "root"):
        p.add_argument(k, type=Path)
    p.add_argument("--first", action="store_true")
    run(**vars(p.parse_args()))
