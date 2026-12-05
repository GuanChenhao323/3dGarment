"""Give published StEm-Net parameters the same one-byte source record as graph decoding."""

import argparse
from math import isfinite
from pathlib import Path

from edit_matched_cap_intents import read
from exchange_sleeve_refinements import author_record
from localize_sleeve_damage import digest
from prepare_recovered_drapes import record_json
from score_mixed_sleeve_query_budget import ARMS, index
from summarize_mixed_export_edits import read as table
from test_mixed_missing_gathers import prepare_actions
from test_one_byte_sleeve_handoff import decode
from test_published_single_gather_edits import atomic_table


def run(a):
    plan = a.cohort / "protocol.json"
    proto = read(a.base / "protocol.json")
    if proto["cohort"] != digest(plan) or proto["precision"] != digest(
        a.precision / "scores.csv"
    ):
        raise ValueError("Different native baseline")
    heads, versions = {}, {}
    roster = read(plan)["roster"]
    for path in a.head:
        registration = read(path / "protocol.json")
        if registration["enrollment"] != digest(plan):
            raise ValueError("Different learned test cohort")
        key = "stem_" + str(registration["steps"])
        rows = table(path / "measurements.csv")
        if (
            key in heads
            or len(rows) != len(roster)
            or any(
                int(r["rank"]) != n or r["split"] != "test"
                for n, r in enumerate(rows, 1)
            )
        ):
            raise ValueError("Incomplete or duplicate official predictions")
        heads[key] = rows
        versions[key] = [
            digest(path / "protocol.json"),
            digest(path / "measurements.csv"),
        ]
    a.out.mkdir(parents=True, exist_ok=True)
    record_json(
        a.out / "protocol.json",
        {
            "cohort": digest(plan),
            "base": digest(a.base / "scores.csv"),
            "precision": proto["precision"],
            "learned": versions,
            "code": digest(Path(__file__)),
            "decoding": "continuous factors on sent active sleeves",
            "readout_threshold": 1.1,
        },
    )
    ref = index(table(a.precision / "scores.csv"), "declared_parameters_7")
    graph = index(table(a.base / "scores.csv"), "modulo_graph")
    all_rows = []
    for n, item in enumerate(roster, 1):
        dest = a.out / f"r{n:03}.csv"
        if not dest.exists():
            bounds, base, _ = author_record(a.data, item)
            rows = []
            for arm in ARMS:
                actions = None
                full, original = ref[n, arm], graph[n, arm]
                for method, predictions in heads.items():
                    h = predictions[n - 1]
                    raw = [float(h[k + "_factor"]) for k in ("left", "right")]
                    available = all(
                        int(h[k + "_present"]) for k in ("left", "right")
                    ) and all(isfinite(x) for x in raw)
                    hint = (
                        tuple(
                            max(lo, min(hi, x))
                            for (lo, hi), x in zip(bounds, raw, strict=True)
                        )
                        if available
                        else None
                    )
                    qs = decode(base, bounds, "modulo", hint)
                    cached = next(
                        (
                            r
                            for r in (full, original)
                            if all(
                                abs(float(r[k]) - q) < 1e-12
                                for k, q in zip(("left_q", "right_q"), qs, strict=True)
                            )
                        ),
                        None,
                    )
                    if cached:
                        rp, ep = int(cached["repair"]), int(cached["edit"])
                        rm, em = float(cached["repair_mm"]), float(cached["edit_mm"])
                    else:
                        if actions is None:
                            actions = prepare_actions(
                                a.data,
                                item,
                                (1.0, 1.0) if arm == "plain" else (1.5, 1.5),
                            )
                        f, e = actions.grade(qs)
                        rp, ep, rm, em = (
                            f["full"],
                            e["full"],
                            f["sleeve_mm"],
                            e["sleeve_mm"],
                        )
                    ask = base[0] >= 127 and (
                        not available or any(x <= 1.1 for x in raw)
                    )
                    rows.append(
                        {
                            "rank": n,
                            "arm": arm,
                            "method": method,
                            "source_mask": item["mask"],
                            "selected": "".join(str(int(q > 1)) for q in qs),
                            "exact": int(
                                "".join(str(int(q > 1)) for q in qs) == item["mask"]
                            ),
                            "bytes": len(base),
                            "repair": rp,
                            "edit": ep,
                            "joint": rp * ep,
                            "repair_mm": rm,
                            "edit_mm": em,
                            "query_extra": int(ask),
                            "refined_joint": int(full["joint"]) if ask else rp * ep,
                            "left_q": qs[0],
                            "right_q": qs[1],
                        }
                    )
            atomic_table(dest, rows)
        all_rows.extend(table(dest))
    atomic_table(a.out / "scores.csv", all_rows)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("data", "cohort", "precision", "base", "out"):
        p.add_argument(name, type=Path)
    p.add_argument("--head", action="append", type=Path, required=True)
    run(p.parse_args())
