"""Check a registered roster prefix directly from completed geometry shards, before CAD scoring."""

import argparse
from pathlib import Path

from edit_matched_cap_intents import read
from exchange_sleeve_refinements import receive, request, requested
from localize_sleeve_damage import digest
from refine_one_byte_sleeves import refinement
from register_paired_sleeve_bodies import load_yaml
from score_mixed_sleeve_query_budget import ARMS
from summarize_mixed_export_edits import read as table
from test_one_byte_sleeve_handoff import decode, encode
from test_published_single_gather_edits import atomic_table

from sewable.core.sleeve_record import pack_sleeves, unpack_sleeves


def run(a):
    plan = a.cohort / "protocol.json"
    roster = read(plan)["roster"]
    if not 1 <= a.first <= len(roster) or read(a.geometry / "protocol.json")[
        "cohort"
    ] != digest(plan):
        raise ValueError("Invalid enrolled prefix")
    base, extras, ranges, references = bytearray(), {}, [], []
    obs = {arm: [] for arm in ARMS}
    for i, item in enumerate(roster[: a.first]):
        folder = a.data.joinpath(*item["gid"].split("__"))
        cfg = folder / (folder.name + "_design_params.yaml")
        if digest(cfg) != item["design"]:
            raise ValueError("Changed original program")
        design = load_yaml(cfg)["design"]
        leaves = [s["sleeve"]["connect_ruffle"] for s in (design["left"], design)]
        bounds = [v["range"] for v in leaves]
        qs = [v["v"] for v in leaves]
        mask = "".join(str(int(q > 1)) for q in qs)
        if mask != item["mask"]:
            raise ValueError("Different sender state")
        p = pack_sleeves(mask, qs, bounds, bilateral_bits=7)
        base.extend(encode(mask, qs, bounds, "modulo"))
        if base[-1] >= 127:
            extras[i] = refinement(p)
        references.append(unpack_sleeves(p, bounds))
        ranges.append(bounds)
        shard = table(a.geometry / f"r{i + 1:03}.csv")
        for arm in ARMS:
            (g,) = [
                r
                for r in shard
                if r["arm"] == arm and r["method"] == "component_graph_mesh"
            ]
            if int(g["rank"]) != i + 1 or g["source_mask"] != mask:
                raise ValueError("Mismatched geometry observation")
            obs[arm].append(g)
    rows = []
    for arm, g in obs.items():
        bitmap = request(base, g)
        selected = requested(base, bitmap)
        response = b"".join(extras[i] for i in selected)
        decoded = receive(base, bitmap, response, ranges, g)
        for i, (b, ref, z, geo, bounds) in enumerate(
            zip(base, references, decoded, g, ranges, strict=True)
        ):
            hint = (
                tuple(float(geo[k]) for k in ("left_q", "right_q"))
                if int(geo["returned"])
                else None
            )
            initial = decode(bytes([b]), bounds, "modulo", hint)
            rows.append(
                {
                    "rank": i + 1,
                    "arm": arm,
                    "source_mask": geo["source_mask"],
                    "geometric_mask": geo["selected"],
                    "base_exact": int(ref == initial),
                    "requested": int(i in selected),
                    "refined_exact": int(ref == z),
                    "left_error": z[0] - ref[0],
                    "right_error": z[1] - ref[1],
                    "batch_base": len(base),
                    "batch_bitmap": len(bitmap),
                    "batch_reply": len(response),
                }
            )
    atomic_table(a.out, rows)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("data", "cohort", "geometry", "out"):
        p.add_argument(name, type=Path)
    p.add_argument("--first", type=int, required=True)
    run(p.parse_args())
