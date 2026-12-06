"""Compare fixed menu-aware and queryable source records on every published reduction."""

import argparse
from functools import cache
from pathlib import Path

import scipy
from edit_matched_cap_intents import read
from localize_sleeve_damage import digest
from prepare_recovered_drapes import record_json
from register_paired_sleeve_bodies import load_yaml
from screen_published_gather_reductions import REQUESTS, decisions, move
from summarize_mixed_export_edits import read as table
from test_gather_edit_sequence import states
from test_mixed_missing_gathers import prepare_actions
from test_published_single_gather_edits import atomic_table, metric

from sewable.core import sleeve_menu, sleeve_prefix


def run(a):
    plan = a.cohort / "protocol.json"
    prior = read(a.prior / "protocol.json")
    if (prior["roster"], prior["edition"], prior["requests"]) != (
        digest(plan),
        scipy.__version__,
        list(REQUESTS),
    ):
        raise ValueError("Different enrolled cohort, edition or reduction menu")
    cases = {
        i: x for i, x in enumerate(read(plan)["roster"], 1) if x["mask"] in ("10", "01")
    }
    old = {
        (int(r["rank"]), float(r["decrement"])): r
        for r in table(a.prior / "screen.csv")
    }
    audits = {
        (int(r["rank"]), float(r["decrement"]), r["method"]): r
        for r in table(a.prior / "replay.csv")
    }
    if set(old) != {(i, d) for i in cases for d in REQUESTS}:
        raise ValueError("Incomplete historical reduction screen")
    a.out.mkdir(parents=True, exist_ok=True)
    record_json(
        a.out / "protocol.json",
        {
            "code": digest(Path(__file__)),
            "codec": digest(Path(sleeve_menu.__file__)),
            "center_codec": digest(Path(sleeve_prefix.__file__)),
            "cohort": digest(plan),
            "previous_screen": digest(a.prior / "screen.csv"),
            "previous_replay": digest(a.prior / "replay.csv"),
            "requests": list(REQUESTS),
            "edition": scipy.__version__,
            "rule": "All natural sources. Fixed 95-cell menu known before export; contrast with earlier fixed and queryable records. Cover all three CAD actions on every request.",
        },
    )
    complete = []
    for i, item in cases.items():
        path = a.out / f"{a.phase}_{i}.csv"
        if path.exists():
            complete.extend(table(path))
            continue
        folder = a.data.joinpath(*item["gid"].split("__"))
        design = folder / (folder.name + "_design_params.yaml")
        if digest(design) != item["design"]:
            raise ValueError("Changed author design")
        cfg = load_yaml(design)["design"]
        leaves = [s["sleeve"]["connect_ruffle"] for s in (cfg["left"], cfg)]
        bounds = tuple(tuple(s["range"]) for s in leaves)
        amounts = tuple(s["v"] for s in leaves)
        mask = item["mask"]
        side = mask.index("1")
        upper = bounds[side][1]
        wire = sleeve_menu.pack_menu_unilateral(mask, amounts, bounds, REQUESTS)
        decoded = sleeve_menu.unpack_menu_unilateral(wire, bounds, REQUESTS)

        def pair(q):
            return (q, 1.0) if side == 0 else (1.0, q)

        rows = []
        if a.phase == "coverage":
            traces, _ = decisions(mask, amounts, bounds, REQUESTS[0])
            values = {m: traces[m][0][side] for m in ("endpoint", "center", "split")}
            values["menu"] = decoded[side]
            for m, val in values.items():
                # Silently choosing survival from a single stored amount only errs
                # for cutoffs between that estimate and the true amount.
                rows.append(
                    {
                        "rank": i,
                        "mask": mask,
                        "method": m,
                        "wrong_fraction": abs(amounts[side] - val) / (upper - 1),
                        "false_survival": int(val > amounts[side]),
                        "known_errors": sum(
                            (val > 1 + d) != (amounts[side] > 1 + d) for d in REQUESTS
                        ),
                    }
                )
        else:
            actions = prepare_actions(a.data, item, (1.0, 1.0))
            if actions.declared != amounts or actions.bounds != bounds:
                raise ValueError("Screen and CAD template differ")

            @cache
            def candidate(qs):
                return (
                    actions.candidate(qs[0])
                    if len(qs) == 1
                    else move(actions, candidate(qs[:-1]), qs[-2], qs[-1])
                )

            @cache
            def target(q):
                return move(actions, actions.source, amounts, q)

            @cache
            def grade(seq, q):
                return metric(candidate(seq), target(q))

            for d in REQUESTS:
                traces, flags = decisions(mask, amounts, bounds, d)
                if any(old[i, d][k] != str(v) for k, v in flags.items()):
                    raise ValueError("Historical screen changed")
                traces["menu"] = tuple(
                    pair(v) for v in states(decoded[side], 1 + d, upper)
                )
                truth = traces["exact"]
                if (traces["menu"][1][side] > 1) != (truth[1][side] > 1):
                    raise ValueError("Menu encoded an incorrect survival state")
                for m, seq in traces.items():
                    r = {
                        "rank": i,
                        "method": m,
                        "decrement": d,
                        "query_bits": int(m == "queried") * flags["query"],
                        "true_survival": flags["exact"],
                        "predicts_survival": int(seq[1][side] > 1),
                    }
                    audit = audits.get((i, d, m))
                    for j, stage in enumerate(("repair", "reduce", "increase")):
                        g = grade(seq[: j + 1], truth[j])
                        ok = int(g["full"])
                        mm = g["sleeve_mm"]
                        if audit is not None:
                            saved = audit[stage + "_mm"]
                            if (
                                ok != int(audit[stage + "_pass"])
                                or (mm is None) != (saved == "")
                                or (mm is not None and abs(float(saved) - mm) > 1e-6)
                            ):
                                raise ValueError(
                                    f"Archived numerical replay differs at {i}, {d}, {m}, {stage}"
                                )
                        r[stage + "_pass"], r[stage + "_mm"] = ok, mm
                    rows.append(r)
            candidate.cache_clear()
            target.cache_clear()
            grade.cache_clear()
        atomic_table(path, rows)
        complete.extend(table(path))
    atomic_table(a.out / (a.phase + ".csv"), complete)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("phase", choices=("coverage", "cad"))
    for k in ("data", "cohort", "prior", "out"):
        p.add_argument(k, type=Path)
    run(p.parse_args())
