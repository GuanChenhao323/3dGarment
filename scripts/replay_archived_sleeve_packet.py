"""Encode a pre-damage side and ruler reading, then match each decoding to an executed edit."""

import argparse
from pathlib import Path

from audit_frozen_native_side_intents import SIDES, samples
from edit_matched_cap_intents import read
from localize_sleeve_damage import digest
from register_paired_sleeve_bodies import load_yaml
from summarize_sleeve_material_repair import read as table
from test_published_single_gather_edits import atomic_table
from test_unilateral_hidden_gather_amount import observed


def encode(mask, ratios, bounds, bits):
    if mask not in ("10", "01"):
        return None
    side = mask.index("1")
    lo, hi = bounds[side]
    fraction = min(1, max(0, (ratios[side] - lo) / (hi - lo)))
    code = round(fraction * ((1 << bits) - 1))
    return (side << bits) | code


def decode(word, bounds, bits):
    side, code = divmod(word, 1 << bits)
    lo, hi = bounds[side]
    return ("10", "01")[side], lo + (hi - lo) * code / ((1 << bits) - 1)


def run(a):
    protocol = read(a.edits / "protocol.json")
    audit, records = samples(a.clean)
    if audit["adapter_sha256"] != protocol["adapter_sha256"]:
        raise ValueError("Different original model")
    sides = {
        (int(r["rank"]), r["damaged_side"], r["method"]): r["selected"]
        for r in table(a.frozen) if r["available"] == "1"
    }
    actions = table(a.amounts)
    by_key = {(int(r["rank"]), r["damage"], r["method"]): r for r in actions}
    ranks = sorted({int(r["rank"]) for r in actions})
    if len(by_key) != len(actions) or set(ranks) != {r["rank"] for r in protocol["cases"].values()}:
        raise ValueError("Unmatched enrollment")
    out = []
    gids = list(records)
    for rank in ranks:
        folder = a.dataset.joinpath(*gids[rank - 1].split("__"))
        spec = folder / (folder.name + "_specification.json")
        cfg = folder / (folder.name + "_design_params.yaml")
        case = protocol["cases"][f"r{rank:03}_left"]
        if digest(spec) != case["source_digest"] or digest(cfg) != case["design_digest"]:
            raise ValueError("Original paper or template changed")
        ratios, flags = observed(read(spec))
        ruler = "".join(str(int(flag)) for flag in flags)
        design = load_yaml(cfg)["design"]
        bounds = [section["sleeve"]["connect_ruffle"]["range"] for section in (design["left"], design)]
        for method in ("source_ruler", "source_model", "source_ruler_3mm"):
            decisions = {sides.get((rank, side, method), "") for side in SIDES}
            if method == "source_ruler_3mm":
                decisions = {ruler}
            if len(decisions) != 1:
                raise ValueError("Archived side decision differs between damages")
            mask = decisions.pop()
            for bits in (4, 8):
                word = encode(mask, ratios, bounds, bits)
                selected, q = decode(word, bounds, bits) if word is not None else ("", None)
                for damage in SIDES:
                    ref = by_key[rank, damage, f"original_{bits}bit"]
                    matched = selected == ref["source"] and abs(q - float(ref["q"])) < 1e-10
                    out.append({
                        "rank": rank, "damage": damage, "method": method,
                        "amount_bits": bits, "word": word, "selected": selected, "q": q,
                        "matched_execution": int(matched),
                        **{key: ref[key] if matched else None for key in
                           ("repair", "edit", "joint", "repair_mm", "edit_mm")},
                    })
    atomic_table(a.out, out)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("clean", "dataset", "edits", "frozen", "amounts", "out"):
        parser.add_argument(name, type=Path)
    run(parser.parse_args())
