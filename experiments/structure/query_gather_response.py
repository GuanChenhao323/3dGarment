"""Do the preselected recipients actually respond to a native parameter change?"""

import argparse
from collections import Counter
from pathlib import Path

from audit_stitch_novelty import records
from check_plan_evidence import render
from grade_stitch_vertex import sealed
from predict_stitch_program import digest, read

from experiments.structure import draw_gather_answer as drawings
from experiments.structure import grade_one_gather as response
from sewable.gen.schema import RATIO_DECIMALS, _safe_name

ask = response.ask
ordered = response.ordered
SOURCE = "32d89d71bd975fa6ff66f7ac81fdeb667e2acb41fd03ad5a2492f051cb4e2310"
REPORT = Path("reports/query_gather_response.csv")
MODES = {"ratio": 1e-6, "physical": 1e-5}
ARMS = ("single", "tied", "all")


def requests(q, p):
    _, seams = ordered.named(p)
    result = {}
    for j in q["all"]:
        kind, d, _ = p["operations"][j]
        if kind != "gather" or d not in (0, 1):
            raise ValueError("Not a directed gather")
        result[j] = (seams[j][d], seams[j][1 - d])
    if len(set(result.values())) != len(result):
        raise ValueError("Duplicate recipient")
    if q["query"] is None:
        if result or q["tied"]:
            raise ValueError("Missing question")
        return None, {k: set() for k in ARMS}
    seed = result[q["query"]]
    return seed, {
        "single": set(),
        "tied": {result[j] for j in q["tied"]} - {seed},
        "all": set(result.values()) - {seed},
    }


def targets(rows, truth):
    def edge(e):
        return _safe_name(e[0], set()), int(e[1])

    addresses = [tuple(edge(e) for e in r["ref"]) for r in rows]
    if len(set(addresses)) != len(rows) or len(rows) != sum(
        t[0] == "gather" for t in truth.values()
    ):
        raise ValueError("Wrong gather inventory")
    for (a, b), row in zip(addresses, rows, strict=True):
        kind, donor, r, _ = truth[ordered.pair(a, b)]
        if (
            kind != "gather"
            or tuple(donor) != a
            or abs(r - round(row["ratio"], RATIO_DECIMALS)) > 1e-6
        ):
            raise ValueError("Changed reference gather")
    return addresses


def evaluate(a, q, p, ref, receipt):
    gt = ordered.expected(*ordered.reference(ref))
    keys = targets(a["rows"], gt)
    seed, peers = requests(q, p)
    if not receipt["unseen"] or (seed in keys) != bool(receipt["answered"]):
        raise ValueError("Different query population")
    probe = a["probe"]
    if probe["status"] not in ("no_candidate", "ok"):
        raise ValueError("Rebuild failed")
    results = []
    for edit in probe["edits"]:
        if edit["status"] != "ok":
            raise ValueError("Nonidentical topology")
        for mode, tol in MODES.items():
            changed = {
                k
                for k, x, y in zip(keys, probe["before"], edit["observed"], strict=True)
                if abs(x[mode] - y[mode]) > tol
            }
            results.append((mode, changed))
    return len(keys), seed, peers, results


def totals(cases, mode, k, multi):
    z = Counter()
    for n, seed, arms, events in cases:
        local = Counter()
        z["gathers"] += n
        for kind, changed in events:
            if mode != kind or (multi and len(changed) < 2):
                continue
            z["edits"] += 1
            z["responses"] += len(changed)
            local["responding"] += bool(changed)
            if seed not in changed:
                continue
            y = changed - {seed}
            pred = arms[k]
            missing = y - pred
            extra = pred - y
            local["active"] += 1
            local["exact"] += pred == y
            local["missed"] += bool(missing)
            local["spurious"] += bool(extra)
            z["true_peers"] += len(y)
            z["covered_by_all"] += len(y & arms["all"])
            z["recovered"] += len(y & pred)
            z["extra"] += len(extra)
            z["omitted"] += len(missing)
        for m in ("responding", "active", "exact", "missed", "spurious"):
            z[m] += local[m]
            z[m + "_designs"] += int(local[m] > 0)
    return {
        "endpoint": mode,
        "scope": "multi" if multi else "all",
        "method": k,
        "designs": len(cases),
        **{
            f: z[f]
            for f in (
                "gathers",
                "edits",
                "responses",
                "responding",
                "responding_designs",
                "active",
                "active_designs",
                "exact",
                "exact_designs",
                "true_peers",
                "covered_by_all",
                "recovered",
                "extra",
                "omitted",
                "missed",
                "missed_designs",
                "spurious",
                "spurious_designs",
            )
        },
    }


def tables(cases):
    rows = [
        totals(cases, m, k, multi)
        for m in MODES
        for multi in (False, True)
        for k in ARMS
    ]
    for k in ARMS:
        a, b = [r for r in rows if r["endpoint"] == "physical" and r["method"] == k]
        gate = (
            a["active_designs"] >= 10
            and b["active"] > 0
            and b["exact"] * 2 >= b["active"]
            and not a["extra"]
        )
        for r in rows:
            if r["method"] == k:
                r["edit_gate"] = int(gate)
    return rows


def inputs(root, paired, refs, source, full):
    store = ask.pred.store.old
    store.private(root)
    if digest(source / "all/done.json") != SOURCE or digest(
        source / "all/source.csv"
    ) != digest(Path("reports/gather_sources_111.csv")):
        raise ValueError("Different edit archive")
    cfg = read(source / "protocol.json")
    orig = paired / "program.val.jsonl"
    if (
        cfg["val"] != digest(orig)
        or cfg["val"] != read(paired / "paired.json")["val"]["program"]["sha256"]
    ):
        raise ValueError("Changed original validation")
    cohort = ordered.cohort(paired, refs)
    if [r["garment_id"] for r in records(orig)] != [r["garment_id"] for r in cohort]:
        raise ValueError("Different ranks")
    si = sealed(source, "all")
    paths = (ask.STUDY, ask.HEIGHT, response.STUDY)
    ids = [store.bind(root / k, drawings.ARCHIVES[k]) for k in paths]
    ranks = [i for i in range(1, 501) if f"case_{i:03d}.json" in si]
    if len(ranks) != 111:
        raise ValueError("Wrong edit population")
    for i in ranks if full else ranks[:8]:
        name = f"case_{i:03d}.json"
        a = store.checked(source, si, i)
        q, h, g = [
            store.checked(root / k, f, i) for k, f in zip(paths, ids, strict=True)
        ]
        if (
            q["input"][ask.HEIGHT] != ids[1][name]
            or g["input"][ask.STUDY] != ids[0][name]
        ):
            raise ValueError("Different archive ranks")
        yield i, a, q, h["plans"]["height"], cohort[i - 1], g


def run(root, paired, refs, source, full, published):
    cases = [evaluate(*data) for _, *data in inputs(root, paired, refs, source, full)]
    block = tables(cases)
    if full:
        for r in block:
            if r["scope"] == "all" and (
                r["gathers"],
                r["edits"],
                r["responses"],
                r["responding"],
            ) != (
                975,
                165,
                *{"ratio": (588, 164), "physical": (547, 152)}[r["endpoint"]],
            ):
                raise ValueError("Different original interventions")
    data = render(block)
    if full and published and data != REPORT.read_bytes():
        raise ValueError("Response table drift")
    print(data.decode("ascii"), end="")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "paired", "refs", "source"):
        p.add_argument(k, type=Path)
    p.add_argument("--full", action="store_true")
    p.add_argument("--published", action="store_true")
    run(**vars(p.parse_args()))
