"""Screen later reductions on natural gathers and replay selected edits on the released CAD."""

import argparse
from pathlib import Path

import scipy
from edit_matched_cap_intents import read
from localize_sleeve_damage import digest
from prepare_recovered_drapes import record_json
from register_paired_sleeve_bodies import load_yaml
from score_mixed_sleeve_query_budget import ARMS, index
from summarize_mixed_export_edits import read as table
from test_gather_edit_sequence import split_decode, split_wire, states
from test_mixed_missing_gathers import prepare_actions
from test_published_single_gather_edits import atomic_table, metric
from test_source_relative_sleeve_substitution import relative

from sewable.core import sleeve_prefix as codec


REQUESTS = (0.025, 0.05, 0.10)


def decisions(mask, amounts, bounds, d):
    side = mask.index("1")

    def pair(q):
        return (q, 1.0) if side == 0 else (1.0, q)

    source = amounts[side]
    upper = bounds[side][1]
    cutoff = 1 + d
    endpoint = codec.pack_prefix(mask, amounts, bounds)
    center = codec.pack_center_unilateral(mask, amounts, bounds)
    split = split_wire(source, upper, side)
    decs = {
        "endpoint": codec.unpack_prefix(endpoint, bounds)[side],
        "center": codec.unpack_center_unilateral(center, bounds)[side],
        "split": split_decode(split, bounds),
        "exact": source,
    }
    traces = {}
    for label, q in decs.items():
        traces[label] = tuple(pair(v) for v in states(q, cutoff, upper))
    residual = codec.reduce_center_unilateral(center, bounds, d)
    query = residual is None
    if query:
        residual = codec.reduce_center_unilateral(
            center, bounds, d, survives=bool(source > cutoff)
        )
    q = residual[side]
    traces["queried"] = (
        traces["center"][0],
        residual,
        pair(min(upper, q + 0.05) if q > 1 else 1.0),
    )
    flags = {k: int(v[1][side] > 1) for k, v in traces.items()}
    if flags["queried"] != flags["exact"]:
        raise ValueError("Adaptive response selected the wrong active set")
    return traces, {
        "endpoint_byte": endpoint[0],
        "center_byte": center[0],
        "split_byte": split[0],
        "query": int(query),
        **flags,
    }


def cohort(a):
    plan = a.cohort / "protocol.json"
    prior = read(a.endpoint / "protocol.json")
    if prior["cohort"] != digest(plan) or prior["edition"] != scipy.__version__:
        raise ValueError("Different roster or drafting edition")
    cases = {
        i: r for i, r in enumerate(read(plan)["roster"], 1) if r["mask"] in ("10", "01")
    }
    baseline = index(table(a.endpoint / "scores.csv"))
    if set(baseline) != {(i, arm) for i in cases for arm in ARMS}:
        raise ValueError("Historical arms incomplete")
    a.out.mkdir(parents=True, exist_ok=True)
    record_json(
        a.out / "protocol.json",
        {
            "roster": digest(plan),
            "baseline": digest(a.endpoint / "scores.csv"),
            "script": digest(Path(__file__)),
            "codec": digest(Path(codec.__file__)),
            "requests": list(REQUESTS),
            "selection": "each query or disagreement, plus first remaining roster control per reduction",
            "receipt": "both sides erased to plain",
            "edition": scipy.__version__,
        },
    )
    return cases, baseline


def screen(a):
    cases, baseline = cohort(a)
    controls = set()
    rows = []
    for i, r in cases.items():
        folder = a.data.joinpath(*r["gid"].split("__"))
        path = folder / (folder.name + "_design_params.yaml")
        if digest(path) != r["design"]:
            raise ValueError("Different template")
        cfg = load_yaml(path)["design"]
        leaves = [b["sleeve"]["connect_ruffle"] for b in (cfg["left"], cfg)]
        bounds = tuple(b["range"] for b in leaves)
        amounts = tuple(b["v"] for b in leaves)
        if not cfg["left"]["enable_asym"]["v"] or r["mask"] != "".join(
            str(int(q > 1)) for q in amounts
        ):
            raise ValueError("Source declaration or side changed")
        for d in REQUESTS:
            _, flags = decisions(r["mask"], amounts, bounds, d)
            if int(baseline[i, "plain"]["new_byte"]) != flags["endpoint_byte"]:
                raise ValueError("Historical byte changed")
            event = (
                flags["query"]
                or len({flags[m] for m in ("endpoint", "center", "split")}) > 1
            )
            selected = "event" if event else "skip"
            if not event and d not in controls:
                selected = "control"
                controls.add(d)
            rows.append(
                {
                    "rank": i,
                    "mask": r["mask"],
                    "decrement": d,
                    "selection": selected,
                    **flags,
                }
            )
    atomic_table(a.out / "screen.csv", rows)


def move(actions, doc, old, new):
    if doc is None or old == new:
        return doc
    return relative(doc, actions.draft(old), actions.draft(new))


def replay(a):
    cases, _ = cohort(a)
    wanted = {}
    for r in table(a.out / "screen.csv"):
        if r["selection"] != "skip":
            wanted.setdefault(int(r["rank"]), []).append(r)
    all_rows = []
    for i, items in wanted.items():
        path = a.out / f"replay_{i}.csv"
        if not path.exists():
            actions = prepare_actions(a.data, cases[i], (1.0, 1.0))
            rows = []
            for r in items:
                d = float(r["decrement"])
                traces, flags = decisions(
                    r["mask"], actions.declared, actions.bounds, d
                )
                if any(str(v) != r[k] for k, v in flags.items()):
                    raise ValueError("Screen and CAD replay disagree")
                truth = traces["exact"]
                targets = [move(actions, actions.source, truth[0], q) for q in truth]
                for method, qs in traces.items():
                    doc = actions.candidate(qs[0])
                    out = {
                        "rank": i,
                        "decrement": d,
                        "selection": r["selection"],
                        "method": method,
                        "true_survival": flags["exact"],
                        "pred_survival": flags[method],
                        "reply_bits": int(method == "queried") * flags["query"],
                    }
                    for j, stage in enumerate(("repair", "reduce", "increase")):
                        if j:
                            doc = move(actions, doc, qs[j - 1], qs[j])
                        grade = metric(doc, targets[j])
                        out[stage + "_pass"] = int(grade["full"])
                        out[stage + "_mm"] = grade["sleeve_mm"]
                    rows.append(out)
            atomic_table(path, rows)
        all_rows.extend(table(path))
    atomic_table(a.out / "replay.csv", all_rows)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=("screen", "replay"))
    for name in ("data", "cohort", "endpoint", "out"):
        p.add_argument(name, type=Path)
    a = p.parse_args()
    (screen if a.action == "screen" else replay)(a)
