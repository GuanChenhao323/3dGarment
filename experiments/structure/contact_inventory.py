"""Type errors that remain under global, per-contact or no reassignment."""

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from audit_ordered_instructions import annotated, rings
from audit_realized_graphs import named
from check_plan_evidence import render
from direct_gather_mode import finish
from draw_port_stream import checked
from plan_conditional_links import PILOT, private
from predict_stitch_program import digest, read, record_json
from scipy.optimize import linear_sum_assignment
from score_coupled_images import cohort
from score_rule_recovery import expected
from score_stitch_program import reference
from stitch_topology import structure

from experiments.structure import audit_substitutions as prior
from experiments.structure import order_command_distance as dist
from sewable.gen.stitch_program import compact

g = prior.g
m = g.model
STUDY = g.STUDY + "/inventory"
SPEC = Path("docs/contact-inventory.md")
KINDS = ("seam_equal", "ease", "gather")
FIELDS = ("global", "contact", "address", "mode_global", "mode_contact")


def key(a, b):
    return tuple(sorted((a[0], b[0])))


def counts(labels):
    if not set(labels) <= set(KINDS):
        raise ValueError("Unknown type")
    return tuple(labels.count(k) for k in KINDS)


def fit(paired, n):
    votes = defaultdict(Counter)
    for _, _, obj in g.base.rows(paired, "program", 0, n):
        types = defaultdict(list)
        for (a, b, _), op in zip(obj["stitches"], obj["relations"], strict=True):
            types[key(a, b)].append(op[0] if op else KINDS[0])
        for k, v in types.items():
            votes[k, len(v)][counts(v)] += 1
    return {k: max(v, key=lambda t, v=v: (v[t], t)) for k, v in votes.items()}


def inventory(component):
    labels = defaultdict(list)
    for u, (_, mate, _, mark) in component.items():
        if mate is not None and u < mate:
            labels[key(u, mate)].append(mark[0])
    return {p: counts(v) for p, v in labels.items()}


def mode(source, bank):
    out = {}
    missing = 0
    for k, v in source.items():
        n = sum(v)
        missing += int((k, n) not in bank)
        out[k] = bank.get((k, n), (n, 0, 0))
    return out, missing


def deficit(a, b):
    if sum(a) != sum(b):
        raise ValueError("Different lengths")
    return sum(max(0, x - y) for x, y in zip(a, b, strict=True))


def totals(parts):
    return tuple(sum(v[j] for p in parts for v in p.values()) for j in range(3))


def cost(parts, targets, bank):
    if len(parts) != len(targets):
        raise ValueError("Unequal component counts")
    raw = list(map(inventory, parts))
    truth = list(map(inventory, targets))
    modes = []
    fallback = 0
    for p in raw:
        v, n = mode(p, bank)
        modes.append(v)
        fallback += n
    result = {
        "pairs": sum(map(len, raw)),
        "fallback": fallback,
        "stitches": sum(totals(raw)),
    }
    for tag, guesses in (("", raw), ("mode_", modes)):
        result[tag + "global"] = deficit(totals(guesses), totals(truth))
        w = np.full((len(parts), len(parts)), np.inf)
        for i, a in enumerate(parts):
            for j, b in enumerate(targets):
                for v in sorted(b):
                    z = dist.extend(a, b, min(a), v)
                    if z is None:
                        continue
                    rename = {x[0]: y[0] for x, y in z.items()}
                    src = {
                        tuple(sorted((rename[p], rename[q]))): h
                        for (p, q), h in guesses[i].items()
                    }
                    if src.keys() != truth[j].keys():
                        raise ValueError("Not a contact bijection")
                    w[i, j] = min(
                        w[i, j], sum(deficit(h, truth[j][k]) for k, h in src.items())
                    )
        result[tag + "contact"] = int(w[linear_sum_assignment(w)].sum())
        if result[tag + "global"] > result[tag + "contact"]:
            raise ValueError("Global bound violation")
    result["address"] = dist.exact(parts, parts, targets)["named"]["kind"]["cost"]
    if result["address"] < result["contact"]:
        raise ValueError("Contact bound violation")
    return result


def protocol(features, paired, refs):
    return {
        "code": digest(Path(__file__)),
        "spec": digest(SPEC),
        "grade": prior.RECEIPT,
        "source": g.protocol(features, paired, refs),
        "training": digest(paired / "program.train.jsonl"),
        "distance": digest(Path(dist.__file__)),
    }


def rows(features, root, paired, refs, ids):
    sources = []
    for name, h, stamp in (
        (g.STUDY, prior.RECEIPT, g.protocol(features, paired, refs)),
        (m.STUDY, g.DRAW, m.protocol(paired, features)),
        (g.prior.model.STUDY, g.prior.DRAW, g.prior.model.protocol(paired)),
        (g.graphs.STUDY, g.prior.prior.DRAW, g.graphs.protocol(paired)),
    ):
        v = g.graphs.verify(root / name, h)
        if read(v[0] / "protocol.json") != stamp:
            raise ValueError("Source drift")
        sources.append(v)
    if (
        digest(paired / "program.train.jsonl")
        != read(paired / "paired.json")["train"]["program"]["sha256"]
    ):
        raise ValueError("Training drift")
    if ids == PILOT and not fit(paired, 128):
        raise ValueError("No training votes")
    bank = fit(paired, 10000)
    truth = cohort(paired, refs)
    for i in ids:
        r, new, a, b = [checked(*v, i) for v in sources]
        k = f"case_{i:03d}.json"
        inputs = [v[1][k] for v in sources]
        if r["input"][:3] != inputs[1:] or new["input"] != inputs[2:]:
            raise ValueError("Unpaired examples")
        row = {"rank": i, "input": inputs, "novel": r["novel"]}
        if r["novel"]:
            ref = truth[i - 1]
            target = rings(
                annotated(
                    structure(json.loads(ref["geometry_text"])),
                    truth=expected(*reference(ref)),
                ),
                True,
            )
            star = g.prior.choices(a, b)["star"]
            added = [new["graphs"][j] for j in new["ranking"]["joint"]]
            keep = star + added[: g.graphs.BUDGET - len(star)]
            scores = {}
            for method, pool in (("star", star), ("keep", keep)):
                for obj in pool:
                    t = compact(obj)
                    if (
                        t in scores
                        or t not in r["assisted"]
                        or not r["assisted"][t]["oriented"]
                    ):
                        continue
                    q = r["plans"][t]["partners"]
                    pred = rings(annotated(named(q), ops=q["operations"]), True)
                    z = cost(pred, target, bank)
                    if int(not z["address"]) != r["assisted"][t]["kind"]:
                        raise ValueError("Type drift")
                    scores[t] = z
                row[method] = (
                    {k: min(v[k] for v in scores.values()) for k in FIELDS}
                    if scores
                    else {}
                )
            row["scores"] = scores
        yield row


def tables(result):
    summary = []
    rows = [v for v in result if v["novel"]]
    if len(rows) != 42:
        raise ValueError("Wrong denominator")
    for method in ("star", "keep"):
        entries = [v[method] for v in rows if v[method]]
        row = {"method": method, "n": len(rows), "ordered": len(entries)}
        for k in FIELDS:
            row[k] = sum(z[k] == 0 for z in entries)
            row[k + "_errors"] = sum(z[k] for z in entries)
        row["mode_gain"] = sum(
            z["contact"] > 0 and not z["mode_contact"] for z in entries
        )
        row["mode_loss"] = sum(
            z["mode_contact"] > 0 and not z["contact"] for z in entries
        )
        summary.append(row)
    z = summary[-1]
    eligible = [v for r in rows for v in r["scores"].values()]
    gate = {
        "candidates": len(eligible),
        **{k: sum(v[k] for v in eligible) for k in ("pairs", "fallback", "stitches")},
        "count_error": int(z["global"] * 2 < z["ordered"]),
        "test_mode": int(z["mode_contact"] >= z["contact"] + 2),
    }
    return {"contact_inventory.csv": summary, "contact_inventory_gate.csv": [gate]}


base = g.base


def run(features, root, paired, refs, first, published):
    private(root)
    if first and published:
        raise ValueError("Full replay only")
    out = root / STUDY
    out.mkdir(exist_ok=True)
    stamp = protocol(features, paired, refs)
    if first:
        record_json(out / "protocol.json", stamp)
    else:
        base.check(out, "first")
        if read(out / "protocol.json") != stamp:
            raise ValueError("Changed protocol")
    if published:
        base.check(out, "all")
    part = "first" if first else "all"
    ids = PILOT if first else range(1, 501)
    result = []
    files = {}
    for i, r in zip(ids, rows(features, root, paired, refs, ids), strict=True):
        f = out / f"case_{i:03d}.json"
        if i != r["rank"]:
            raise ValueError("Wrong rank")
        obj = json.loads(compact({**r, "source": digest(out / "protocol.json")}))
        if published or (not first and i in PILOT):
            if read(f) != obj:
                raise ValueError("Evidence drift")
        else:
            record_json(f, obj)
        files[f.name] = digest(f)
        result.append(r)
        if i % 50 == 0:
            print(i, flush=True)

    reports = {} if first else tables(result)
    if not published:
        finish(out, part, files, reports)
    for name, table in reports.items():
        if render(table) != (out / part / name).read_bytes() or (
            published and render(table) != Path("reports", name).read_bytes()
        ):
            raise ValueError("Report drift")
    print(part, digest(out / part / "done.json"), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("features", "root", "paired", "refs"):
        p.add_argument(k, type=Path)
    p.add_argument("--first", action="store_true")
    p.add_argument("--published", action="store_true")
    run(**vars(p.parse_args()))
