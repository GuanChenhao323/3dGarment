"""Measure how much the known-template repair depends on knowing the original gathering amount."""

import argparse
import json
from copy import deepcopy
from functools import cache
from pathlib import Path
from tempfile import TemporaryDirectory

from audit_frozen_native_side_intents import SIDES, measure, samples
from edit_matched_cap_intents import read
from estimate_cap_fullness_from_surface import draft_design
from infer_shared_construction_factors import oriented_lengths
from localize_sleeve_damage import digest
from prepare_recovered_drapes import record_json
from register_paired_sleeve_bodies import load_yaml
from summarize_complete_published_frozen import read as table
from test_published_single_gather_edits import atomic_table, metric
from test_source_relative_sleeve_substitution import relative
from transfer_sleeve_witnesses import cap_edges

from sewable.core.pattern import load_garmentcode
from sewable.gen.schema import geometry_text


def observed(doc, *, fine=False):
    obj = json.loads(
        geometry_text(
            load_garmentcode(doc), stitch_lengths=True, include_placement=True
        )
    )
    joins = cap_edges(obj)
    lens = oriented_lengths(obj)
    ratios = []
    flags = []
    for s in SIDES:
        arcs = [lens[joins[s, h]] for h in ("f", "b")]
        ratios.append(sum(a for a, b in arcs) / sum(b for a, b in arcs))
        fine_flag, excess_mm = measure(obj, s, joins)
        flags.append(bool(fine_flag) if fine else excess_mm > 3)
    return ratios, flags


def snapped(q, lo, hi, bits):
    levels = (1 << bits) - 1
    return lo + (hi - lo) * round((q - lo) / (hi - lo) * levels) / levels


def process(a, n, gid, cases, bank):
    f = a.dataset.joinpath(*gid.split("__"))
    cfg = f / (f.name + "_design_params.yaml")
    spec = f / (f.name + "_specification.json")
    design = load_yaml(cfg)["design"]

    def props(d):
        return [
            (d["left"] if s == "left" else d)["sleeve"]["connect_ruffle"] for s in SIDES
        ]

    leaves = props(design)
    declared = tuple(v["v"] for v in leaves)
    bounds = tuple(tuple(v["range"]) for v in leaves)
    truth = tuple(int(x > 1) for x in declared)
    mask = "".join(map(str, truth))
    if sum(truth) != 1:
        raise ValueError("Unexpected source")
    selected = truth.index(1)
    legal_low, legal_high = bounds[selected]
    for v in leaves:
        v["v"] = 1.0

    @cache
    def draft(qs):
        d = deepcopy(design)
        for q, leaf in zip(qs, props(d), strict=True):
            if not leaf["range"][0] <= q <= leaf["range"][1]:
                return None
            leaf["v"] = q
        return draft_design(gid, f, d)

    def apply(doc, before, after):
        base, alt = draft(before), draft(after)
        return (
            relative(doc, base, alt)
            if doc is not None and base is not None and alt is not None
            else None
        )

    def future(qs):
        return tuple(
            min(hi, q + 0.05 * t)
            for q, t, (_, hi) in zip(qs, truth, bounds, strict=True)
        )

    def states(q, flags):
        return tuple(q if flag else 1.0 for flag in flags)

    def clip(q):
        return max(legal_low, min(legal_high, q))

    src = read(spec)
    tgt = apply(src, declared, future(declared))
    source_q = clip(observed(src)[0][selected])
    out = []
    for i, s in enumerate(SIDES):
        key = f"r{n:03}_{s}"
        c = cases[key]
        if (
            mask != c["source"]
            or digest(cfg) != c["design_digest"]
            or digest(spec) != c["source_digest"]
        ):
            raise ValueError("Changed source")
        inc = read(a.edits / (key + ".json"))
        ratios, flags = observed(inc)
        incoming_q = clip(
            max((q for q, on in zip(ratios, flags, strict=True) if on), default=1.0)
        )
        for name, q in (
            ("incoming", incoming_q),
            ("original_ruler", source_q),
            ("original_4bit", snapped(source_q, legal_low, legal_high, 4)),
            ("original_8bit", snapped(source_q, legal_low, legal_high, 8)),
            ("declared_with_ruler", max(declared)),
            ("registered", max(declared)),
        ):
            on = tuple(map(int, c["received"])) if name == "registered" else flags
            desired = states(q, truth)
            fixed = apply(inc, states(q, on), desired)
            edited = apply(fixed, desired, future(desired))
            rp, ep = metric(fixed, src), metric(edited, tgt)
            if name == "registered":
                old = bank[n, s, mask]
                if (rp["full"], ep["full"]) != (
                    int(old["repair"]),
                    int(old["edit"]),
                ) or abs(rp["sleeve_mm"] - float(old["repair_sleeve_mm"])) > 1e-6:
                    raise ValueError("Reference execution changed")
            out.append(
                {
                    "rank": n,
                    "damage": s,
                    "removed": truth[i],
                    "method": name,
                    "source": mask,
                    "observed": "".join(str(int(v)) for v in on),
                    "q": q,
                    "declared_q": max(declared),
                    "repair": rp["full"],
                    "edit": ep["full"],
                    "joint": rp["full"] * ep["full"],
                    "repair_mm": rp["sleeve_mm"],
                    "edit_mm": ep["sleeve_mm"],
                }
            )
    return out


def run(a):
    a.out.mkdir(parents=True, exist_ok=True)
    proto = read(a.edits / "protocol.json")
    config, rec = samples(a.clean)
    if config["adapter_sha256"] != proto["adapter_sha256"]:
        raise ValueError("Changed source inputs")
    cases = proto["cases"]
    bank = {
        (int(r["rank"]), r["damage"], r["mask"]): r
        for r in table(a.edits / "damage_action_bank.csv")
    }
    ranks = sorted({c["rank"] for c in cases.values()})
    if a.first:
        ranks = ranks[:1]
    record_json(
        a.out / "protocol.json",
        {
            "script": digest(Path(__file__)),
            "edits": digest(a.edits / "protocol.json"),
            "bank": digest(a.edits / "damage_action_bank.csv"),
            "ranks": ranks,
        },
    )
    results = []
    for n in ranks:
        p = a.out / f"r{n:03}.csv"
        if not p.exists():
            with TemporaryDirectory(dir=a.out) as td:
                temp = Path(td) / p.name
                atomic_table(temp, process(a, n, list(rec)[n - 1], cases, bank))
                temp.replace(p)
        results.extend(table(p))
    atomic_table(a.out / "scores.csv", results)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("clean", "dataset", "edits", "out"):
        p.add_argument(key, type=Path)
    p.add_argument("--first", action="store_true")
    run(p.parse_args())
