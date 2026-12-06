"""Replay the frozen reduction events and controls on each garment's paired released body."""

import argparse
from functools import cache
from pathlib import Path

import scipy
from edit_matched_cap_intents import read
from localize_sleeve_damage import digest
from prepare_recovered_drapes import record_json
from screen_published_gather_reductions import REQUESTS, decisions, move
from summarize_mixed_export_edits import read as table
from test_gather_edit_sequence import states
from test_mixed_missing_gathers import prepare_actions
from test_published_single_gather_edits import atomic_table, metric

from sewable.core.sleeve_menu import pack_menu_unilateral, unpack_menu_unilateral


def run(a):
    plan = a.cohort / "protocol.json"
    prior = read(a.prior / "protocol.json")
    if prior["roster"] != digest(plan) or prior["edition"] != scipy.__version__:
        raise ValueError("Changed source cohort or drafting edition")
    roster = read(plan)["roster"]
    cases = {}
    for r in table(a.prior / "screen.csv"):
        if r["selection"] != "skip":
            cases.setdefault(int(r["rank"]), []).append(r)
    archived = {
        (int(r["rank"]), float(r["decrement"]), r["method"]): r
        for r in table(a.prior / "replay.csv")
    }
    a.out.mkdir(parents=True, exist_ok=True)
    record_json(
        a.out / "protocol.json",
        {
            "script": digest(Path(__file__)),
            "roster": digest(plan),
            "screen": digest(a.prior / "screen.csv"),
            "replay": digest(a.prior / "replay.csv"),
            "methods": ["endpoint", "center", "split", "queried", "exact", "menu"],
            "rule": "Retain every selected default-body event and control. Require the paired natural design file to be byte-identical; require different released body and pattern. Transfer the original author bytes. Add an exact-tie reduction for each event. Grade each stage on its own body.",
        },
    )
    all_rows = []
    for rank, items in cases.items():
        path = a.out / f"rank_{rank}.csv"
        if path.exists():
            all_rows.extend(table(path))
            continue
        item = roster[rank - 1]
        session, original, sid = item["gid"].split("__")
        if original != "default_body":
            raise ValueError("Unexpected source body partition")
        names = ("default_body", "random_body")
        dirs = [a.data / session / n / sid for n in names]
        for folder in dirs:
            if digest(folder / (sid + "_design_params.yaml")) != item["design"]:
                raise ValueError("Paired releases use different source programs")
        for suffix in ("_body_measurements.yaml", "_specification.json"):
            if digest(dirs[0] / (sid + suffix)) == digest(dirs[1] / (sid + suffix)):
                raise ValueError(
                    "Expected an independent fit and a distinct released cut"
                )
        rows = []
        amounts = bounds = None
        for body_type in names:
            body_item = {**item, "gid": "__".join((session, body_type, sid))}
            ac = prepare_actions(a.data, body_item, (1.0, 1.0))
            if amounts is None:
                amounts, bounds = ac.declared, ac.bounds
            elif ac.declared != amounts or ac.bounds != bounds:
                raise ValueError("Changed author amount or range")

            @cache
            def candidate(qs):
                if len(qs) == 1:
                    return ac.candidate(qs[0])
                return move(ac, candidate(qs[:-1]), qs[-2], qs[-1])

            @cache
            def target(q):
                return move(ac, ac.source, amounts, q)

            @cache
            def grade(qs, target_amount):
                return metric(candidate(qs), target(target_amount))

            side = item["mask"].index("1")
            menu = pack_menu_unilateral(item["mask"], amounts, bounds, REQUESTS)
            q = unpack_menu_unilateral(menu, bounds, REQUESTS)[side]
            requests = [(r["selection"], float(r["decrement"]), r) for r in items]
            if any(r["selection"] == "event" for r in items):
                requests.append(("tie", amounts[side] - 1.0, None))
            for label, d, r in requests:
                traces, flags = decisions(item["mask"], amounts, bounds, d)
                if r is not None and any(
                    str(value) != r[k] for k, value in flags.items()
                ):
                    raise ValueError("Original source packet or survival changed")
                traces["menu"] = tuple(
                    (v, 1.0) if side == 0 else (1.0, v)
                    for v in states(q, 1.0 + d, bounds[side][1])
                )
                truth = traces["exact"]
                codes = {m: flags[m + "_byte"] for m in ("endpoint", "center", "split")}
                codes.update(menu=menu[0], queried=flags["center_byte"], exact=None)
                for method, seq in traces.items():
                    byte = codes[method]
                    row = {
                        "rank": rank,
                        "body": body_type,
                        "case": label,
                        "decrement": d,
                        "method": method,
                        "byte": byte,
                        "reply_bits": int(method == "queried") * flags["query"],
                        "truth": int(truth[1][side] > 1),
                        "survives": int(seq[1][side] > 1),
                    }
                    for j, stage in enumerate(("repair", "reduce", "increase")):
                        g = grade(seq[: j + 1], truth[j])
                        row[stage + "_pass"], row[stage + "_mm"] = (
                            int(g["full"]),
                            g["sleeve_mm"],
                        )
                        if (
                            body_type == "default_body"
                            and label != "tie"
                            and method != "menu"
                        ):
                            check = archived[rank, d, method]
                            val = check[stage + "_mm"]
                            if (
                                row[stage + "_pass"] != int(check[stage + "_pass"])
                                or (val == "") != (g["sleeve_mm"] is None)
                                or (val and abs(float(val) - g["sleeve_mm"]) > 1e-6)
                            ):
                                raise ValueError("Default-body CAD control changed")
                    rows.append(row)
            target.cache_clear()
            candidate.cache_clear()
            grade.cache_clear()
        atomic_table(path, rows)
        all_rows.extend(table(path))
    atomic_table(a.out / "scores.csv", all_rows)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("data", "cohort", "prior", "out"):
        p.add_argument(k, type=Path)
    run(p.parse_args())
