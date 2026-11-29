"""Predict both seam errors and intentional fullness from anonymous or named construction roles."""

import argparse
import json
from collections import defaultdict
from functools import cache
from itertools import islice
from pathlib import Path
from statistics import median

from calibrate_seam_residuals import relations
from compare_visible_repairs import length_relation, pair
from evaluate_contextual_seam_lengths import selected_rows
from score_mixed_intent_garments import prediction
from transfer_seam_topology import fingerprint, layout


def role(model, key, colors, edges):
    if model == "named":
        return (key, edges), edges
    sides = tuple(colors[e] for e in edges)
    return tuple(sorted(sides)), sides


def operator(label, edges, sides):
    if label is None:
        return None, None
    if label[0] == "seam_equal":
        return ("seam_equal", None), None
    if sides[0] == sides[1]:
        return None, None
    which = sides[edges.index(tuple(label[1]))]
    return (label[0], which), label[3]


def switch_factor(guesses, candidate):
    if (
        len(guesses) == 1
        and candidate[0] == "gather"
        and guesses[0][:3] == candidate[:3]
    ):
        return [candidate]
    return guesses


def train(path, forbidden):
    seen = set()
    bank = defaultdict(lambda: defaultdict(list))
    with path.open() as f:
        for r in map(json.loads, islice(f, 16000)):
            design = r["design_id"]
            if (
                r["split"] != "train"
                or r["meta"].get("perturb_geometry")
                or design in forbidden
            ):
                raise ValueError("Expected disjoint clean training designs")
            if "__default_body__" not in r["id"] or design in seen:
                continue
            seen.add(design)
            key = layout(json.loads(r["geometry_text"]))
            family, colors = fingerprint(key)
            truth = relations(r["messages"][-1]["content"][0]["text"])
            per_design = defaultdict(list)
            for edges in key[1]:
                target = truth[edges]
                c = target[0] if len(target) == 1 else None
                for model in ("named", "anonymous"):
                    index, sides = role(model, key, colors, edges)
                    per_design[model, index].append(operator(c, edges, sides))
            for index, values in per_design.items():
                operators = {op for op, _ in values}
                vote = (None, None)
                if len(operators) == 1 and None not in operators:
                    op = values[0][0]
                    factor = median(n for _, n in values) if op[1] is not None else None
                    vote = (op, factor)
                bank[index][family].append(vote)
    return bank


def run(a):
    roster = (
        None
        if str(a.roster) == "first500"
        else set(json.loads(a.roster.read_text())["ids"])
    )
    views = {name: selected_rows(path, 500, roster) for name, path in a.view}
    forbidden = {r["design_id"] for rows in views.values() for r in rows.values()}
    bank = train(a.train, forbidden)
    raw_files = dict(a.generator or ())

    @cache
    def unanimous(model, key, exclude):
        votes = [
            v
            for family, group in bank[model, key].items()
            if family != exclude
            for v in group
        ]
        classes = {op for op, _ in votes}
        if len(votes) < 15 or len(classes) != 1 or None in classes:
            return None
        op = votes[0][0]
        return op, median(f for _, f in votes) if op[1] is not None else None

    for name, rows in views.items():
        raw = (
            selected_rows(raw_files[name], None, set(rows)) if name in raw_files else {}
        )
        predictions = defaultdict(list)
        for gid, row in rows.items():
            if row["split"] != "val":
                raise ValueError("Expected validation design")
            obj = json.loads(row["geometry_text"])
            key = layout(obj)
            family, colors = fingerprint(key)
            guesses = prediction(raw[gid]["text"]) if raw else {}
            arms = defaultdict(list)
            for a0, b0, _, la, lb in obj["stitches"]:
                edges = pair(a0, b0)
                observed = length_relation(a0, b0, la, lb)
                for mode in ("named", "anonymous", "transfer"):
                    model = "anonymous" if mode == "transfer" else mode
                    index, sides = role(model, key, colors, edges)
                    vote = unanimous(
                        model, index, family if mode == "transfer" else None
                    )
                    proposed = None
                    if vote:
                        (kind, side), factor = vote
                        if side is None:
                            proposed = [kind, *observed[1:3]]
                        else:
                            i = sides.index(side)
                            proposed = [
                                kind,
                                list(edges[i]),
                                list(edges[1 - i]),
                                factor,
                            ]
                    arms[mode].append(proposed or observed)
                    if raw:
                        if mode == "transfer":
                            generated = guesses.get(edges, [])
                            arms["observed_factor"].extend(
                                switch_factor(generated, observed)
                            )
                            arms["transfer_factor"].extend(
                                switch_factor(generated, proposed or observed)
                            )
                        arms[mode + "_generator"].extend(
                            [proposed] if proposed else guesses.get(edges, [])
                        )
            for mode, labels in arms.items():
                predictions[mode].append(
                    {"id": gid, "text": json.dumps({"constraints": labels})}
                )
        for mode, records in predictions.items():
            file = a.out / f"{name}_{mode}.jsonl"
            data = "".join(json.dumps(r) + "\n" for r in records).encode()
            if file.exists() and file.read_bytes() != data:
                raise ValueError("Existing prediction differs")
            if not file.exists():
                file.write_bytes(data)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for field in ("train", "roster", "out"):
        parser.add_argument("--" + field, required=True, type=Path)
    parser.add_argument("--view", nargs=2, action="append", required=True)
    parser.add_argument("--generator", nargs=2, action="append")
    args = parser.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    run(args)
