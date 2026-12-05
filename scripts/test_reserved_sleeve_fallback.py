"""Reserve the next bilateral designs, then test graph/neural substitution against native edits."""

import argparse
from pathlib import Path
from tempfile import TemporaryDirectory

from compare_mixed_stemnet_edits import register as register_inputs
from edit_matched_cap_intents import read
from exchange_sleeve_refinements import author_record
from localize_sleeve_damage import digest
from prepare_recovered_drapes import record_json
from score_mixed_sleeve_query_budget import ARMS
from summarize_mixed_export_edits import read as table
from test_mixed_export_gather_edits import evaluate
from test_mixed_missing_gathers import prepare_actions
from test_one_byte_sleeve_handoff import decode
from test_published_single_gather_edits import atomic_table

from sewable.core.sleeve_record import unpack_sleeves


def register(a):
    from types import SimpleNamespace

    cohort = read(a.sixth / "protocol.json")
    if cohort["positions"] != [1345, 1728]:
        raise ValueError("Wrong held-out window")
    pairs = [
        (i, item) for i, item in enumerate(cohort["roster"], 1) if item["mask"] == "11"
    ]
    a.out.mkdir(parents=True, exist_ok=True)
    record_json(
        a.out / "protocol.json",
        {
            "parent": digest(a.sixth / "protocol.json"),
            "source_ranks": [i for i, _ in pairs],
            "roster": [item for _, item in pairs],
            "official_split": cohort["official_split"],
            "fourth_window": cohort["fourth_window"],
            "rule": digest(Path(__file__).with_name("test_sleeve_decoder_fallback.py")),
            "trial": digest(Path(__file__)),
        },
    )
    register_inputs(SimpleNamespace(data=a.data, cohort=a.out, out=a.out / "inputs"))


def grade(a):
    plan = read(a.cohort / "protocol.json")
    meta = read(a.predictions / "protocol.json")
    cal = read(a.geometry / "protocol.json")
    if (
        plan["trial"] != digest(Path(__file__))
        or meta["steps"] != 1000
        or meta["enrollment"] != digest(a.cohort / "protocol.json")
        or cal["cohort"] != plan["fourth_window"]
    ):
        raise ValueError("Mismatched predictions, cohort or threshold")
    predictions = table(a.predictions / "measurements.csv")
    a.out.mkdir(parents=True, exist_ok=True)
    record_json(
        a.out / "protocol.json",
        {
            "cohort": meta["enrollment"],
            "learned": digest(a.predictions / "measurements.csv"),
            "geometry": digest(a.geometry / "protocol.json"),
        },
    )
    results = []
    for i, (rank, item, h) in enumerate(
        zip(plan["source_ranks"], plan["roster"], predictions, strict=True), 1
    ):
        if int(h["rank"]) != i or h["split"] != "test":
            raise ValueError("Wrong observation order")
        dest = a.out / f"r{rank:03}.csv"
        if not dest.exists():
            with TemporaryDirectory(dir=a.out) as tmp:
                obs = evaluate(a.data, rank, item, cal["tolerance"], Path(tmp))
            bound, base, full = author_record(a.data, item)
            neural = None
            if all(int(h[s + "_present"]) for s in ("left", "right")):
                import math

                raw = [float(h[s + "_factor"]) for s in ("left", "right")]
                if all(math.isfinite(v) for v in raw):
                    neural = tuple(
                        min(hi, max(lo, v))
                        for v, (lo, hi) in zip(raw, bound, strict=True)
                    )
            nq = decode(base, bound, "modulo", neural)
            rows = []
            for arm, damage in zip(ARMS, ((1.0, 1.0), (1.5, 1.5)), strict=True):
                g = next(
                    r
                    for r in obs
                    if r["arm"] == arm and r["method"] == "component_graph_mesh"
                )
                available = bool(int(g["returned"]))
                hint = (g["left_q"], g["right_q"]) if available else None
                gq = decode(base, bound, "modulo", hint)
                flags = [not available or g["selected"][k] == "0" for k in range(2)]
                choices = {
                    "graph": gq,
                    "optimized": nq,
                    "replace_both": nq if any(flags) else gq,
                    "replace_side": tuple(
                        nq[k] if v else gq[k] for k, v in enumerate(flags)
                    ),
                    "full": unpack_sleeves(full, bound),
                }
                actions = prepare_actions(a.data, item, damage)
                for name, q in choices.items():
                    rp, ed = actions.grade(q)
                    rows.append(
                        {
                            "rank": rank,
                            "method": name,
                            "arm": arm,
                            "bytes": len(full) if name == "full" else len(base),
                            "joint": int(rp["full"] and ed["full"]),
                            "repair": rp["full"],
                            "edit": ed["full"],
                            "repair_mm": rp["sleeve_mm"],
                            "edit_mm": ed["sleeve_mm"],
                            "cap_mm": ed["cap_mm"],
                        }
                    )
            atomic_table(dest, rows)
        results.extend(table(dest))
    atomic_table(a.out / "scores.csv", results)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    subs = p.add_subparsers(required=True)
    for func, args in (
        (register, ("data", "sixth", "out")),
        (grade, ("data", "cohort", "predictions", "geometry", "out")),
    ):
        sp = subs.add_parser(func.__name__)
        for k in args:
            sp.add_argument(k, type=Path)
        sp.set_defaults(func=func)
    a = p.parse_args()
    a.func(a)
