"""Follow every contact-clean prospective CAD rescue into native repair and editing."""

import argparse
from copy import copy
from pathlib import Path

from assemble_missed_mixed_gather import prepare_settings, simulate_routes, store
from edit_matched_cap_intents import read
from exchange_sleeve_refinements import author_record
from localize_sleeve_damage import digest
from prepare_recovered_drapes import record_json
from query_mixed_export_disagreements import edited_pair
from score_mixed_sleeve_query_budget import index
from summarize_mixed_export_edits import read as table
from summarize_sleeve_exchange_actions import summarize
from test_mixed_missing_gathers import prepare_actions
from test_one_byte_sleeve_handoff import decode
from test_published_single_gather_edits import atomic_table, metric

from sewable.core.sleeve_record import unpack_sleeves


def run(a):
    plan = a.cohort / "protocol.json"
    if any(
        read(d / "protocol.json")["cohort"] != digest(plan)
        for d in (a.geometry, a.contacts)
    ):
        raise ValueError("Incompatible contact or drape observations")
    groups = [table(f) for f in a.batches]
    summarize(table(a.ticks), groups)
    native = index([r for rows in groups for r in rows])
    graph = index(table(a.geometry / "scores.csv"), "component_graph_mesh")
    contacts = {int(r["rank"]): r for r in table(a.contacts / "scores.csv")}
    roster = read(plan)["roster"]
    if set(contacts) != set(range(1, len(roster) + 1)):
        raise ValueError("Incomplete contact audit")
    selected = []
    for n, item in enumerate(roster, 1):
        r = native[n, "plain"]
        if (
            item["mask"] != r["source_mask"]
            or contacts[n]["source_mask"] != item["mask"]
        ):
            raise ValueError("Different enrollment")
        if (
            int(contacts[n]["valid"])
            and int(r["requested"])
            and not (int(r["base_repair"]) and int(r["base_edit"]))
            and int(r["exchange_repair"])
            and int(r["exchange_edit"])
        ):
            selected.append(n)
    a.out.mkdir(parents=True, exist_ok=True)
    record_json(
        a.out / "protocol.json",
        {
            "cohort": digest(plan),
            "contacts": digest(a.contacts / "scores.csv"),
            "geometry": digest(a.geometry / "scores.csv"),
            "ticks": digest(a.ticks),
            "native": [digest(f) for f in a.batches],
            "eligible": selected,
            "implementation": digest(Path(__file__)),
            "solver_workflow": digest(
                Path(__file__).with_name("assemble_missed_mixed_gather.py")
            ),
        },
    )
    for n in selected:
        item = roster[n - 1]
        sample = a.data.joinpath(*item["gid"].split("__"))
        task = copy(a)
        task.out = a.out / f"r{n:03}"
        sim = prepare_settings(task, sample)
        actions = prepare_actions(a.data, item, (1.0, 1.0))
        bounds, base, full = author_record(a.data, item)
        g = graph[n, "plain"]
        hint = (
            tuple(float(g[k]) for k in ("left_q", "right_q"))
            if int(g["returned"])
            else None
        )
        refdocs = (actions.source, actions.target)
        refs = [store(task.out, sample.name, doc) for doc in refdocs]
        routes = []
        for method, pair in (
            ("base", decode(base, bounds, "modulo", hint)),
            ("exchange", unpack_sleeves(full, bounds)),
        ):
            for stage, doc, truth, ref in zip(
                ("repair", "edit"),
                edited_pair(actions, pair),
                refdocs,
                refs,
                strict=True,
            ):
                score = metric(doc, truth)
                expected = native[n, "plain"]
                if (
                    score["full"] != int(expected[method + "_" + stage])
                    or abs(
                        score["sleeve_mm"]
                        - float(expected[method + "_" + stage + "_mm"])
                    )
                    > 1e-7
                ):
                    raise ValueError("Native repair or editing score differs")
                cut = store(task.out, sample.name, doc)
                routes.append(
                    {
                        "rank": n,
                        "method": method,
                        "stage": stage,
                        "source_mask": item["mask"],
                        "paper_pass": score["full"],
                        "paper_mm": score["sleeve_mm"],
                        "cut": cut.parent.name,
                        "reference": ref.parent.name,
                    }
                )
        atomic_table(task.out / "routes.csv", routes)
        record_json(
            task.out / "protocol.json",
            {
                "cohort": digest(plan),
                "rank": n,
                "selection": digest(a.out / "protocol.json"),
                "cut_routes": digest(task.out / "routes.csv"),
                "reference": digest(a.reference / "protocol.json"),
                "settings": digest(task.config),
            },
        )
        if not a.prepare_only:
            simulate_routes(task, sample, sim, routes)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in (
        "data",
        "cohort",
        "geometry",
        "contacts",
        "ticks",
        "reference",
        "system",
        "body",
        "texture",
        "out",
    ):
        p.add_argument(name, type=Path)
    p.add_argument("batches", nargs="+", type=Path)
    p.add_argument("--prepare-only", action="store_true", help="Register all eligible cuts before running a solver.")
    run(p.parse_args())
