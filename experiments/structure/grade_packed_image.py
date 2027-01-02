"""Grade image-only and count-assisted outputs with one signed correspondence."""

import argparse
import json
from pathlib import Path

from predict_stitch_program import digest, read
from score_stitch_program import ERRORS, parse_output

from experiments.structure import draw_packed_image as draw
from sewable.gen.stitch_program import compact

grade = draw.grade
store = draw.store
STUDY = "packed_image_grade"
ARMS = ("plain", "program", "plain_count", "program_count")
PAIRS = (
    ("program", "plain"),
    ("program_count", "plain_count"),
    ("plain_count", "plain"),
    ("program_count", "program"),
)
BINARY = (
    "count",
    "valid",
    "parsed",
    "panels",
    "ordered",
    "stitches",
    "both",
    "incidence",
    "sewn_order",
    "oriented",
    "exact",
    "kind",
    "directed",
    "full",
)
REAL = ("pair", "signed_pair", "ports", "ends")
COMPARE = ("count", "ordered", "both", "incidence", "oriented", "exact", "full")
FILES = ("packed_image_scores.csv", "packed_image_pairs.csv", "packed_image_gate.csv")


def addresses(d):
    sizes, edges = d
    slots = {p: i for i, p in enumerate(sizes)}
    pairs = set()
    ports = set()
    total = 0
    ends = set()
    for n in sizes.values():
        total += n
        ends.add(total)
    for (p, i), (q, j), f in edges:
        a, b = sorted(((slots[p], i), (slots[q], j)))
        ports.update((a, b))
        pairs.add((a, b, f))
    return {
        "pair": {(a, b) for a, b, _ in pairs},
        "signed_pair": pairs,
        "ports": ports,
        "ends": ends,
    }


def score(v, target, truth):
    row = dict.fromkeys(BINARY + REAL, 0)
    row["count"] = int(v["count"] == sum(target[0].values()))
    if "failure" in v:
        return row
    plan = v["plan"]
    data = grade.named(plan)
    raw = grade.structure(v["drawing"])
    if (
        list(data[0].values()) != list(raw[0].values())
        or addresses(data) != addresses(raw)
        or plan["stitches"] != v["drawing"]["stitches"]
        or sum(data[0].values()) != v["count"]
    ):
        raise ValueError("Different drawing")
    row.update({k: t for k, t in grade.levels(data, target).items() if k in BINARY})
    row["ordered"] = int(list(data[0].values()) == list(target[0].values()))
    row["panels"] = int(len(data[0]) == len(target[0]))
    row["stitches"] = int(len(data[1]) == len(target[1]))
    if row["both"]:
        level = grade.match(
            grade.rings(grade.annotated(data, ops=plan["operations"]), True), truth
        )
        if int(level > 0) != row["oriented"]:
            raise ValueError("Signed order mismatch")
        for j, k in enumerate(("kind", "directed", "full"), 2):
            row[k] = int(level >= j)
    a, b = addresses(data), addresses(target)
    for k in REAL:
        row[k] = 2 * len(a[k] & b[k]) / (len(a[k]) + len(b[k]))
    try:
        p, _, _ = parse_output(compact(v["drawing"]), "geometry")
        row["parsed"] = int(not p.meta["rejected"])
    except ERRORS as exc:
        row["issue"] = str(exc)
    return row


def evaluate(items, ref):
    blind, oracle, hist = items
    target = grade.structure(json.loads(ref["geometry_text"]))
    truth = grade.rings(
        grade.annotated(target, truth=grade.expected(*grade.reference(ref))), True
    )
    result = {}
    for arm in draw.fit.ARMS:
        a, b = blind["outputs"][arm], oracle["outputs"][arm]
        if arm == "plain" and any(
            any(v["plan"]["operations"]) for v in (a, b) if "plan" in v
        ):
            raise ValueError("Plain command leakage")
        if b["count"] != sum(target[0].values()) or (
            a["count"] == b["count"] and a != b
        ):
            raise ValueError("Count intervention drift")
        result[arm] = score(a, target, truth)
        result[arm + "_count"] = score(b, target, truth)
    return {**{k: hist[k] for k in ("unseen", "novel", "group")}, "outputs": result}


def tables(rows):
    totals = {}
    pairs = []
    for g, n in grade.SIZES.items():
        seq = [r for r in rows if g == "all" or r[g]]
        if len(seq) != n:
            raise ValueError("Cohort drift")
        data = [r["outputs"] for r in seq]
        for arm in ARMS:
            totals[g, arm] = {
                "group": g,
                "arm": arm,
                "n": n,
                **{k: sum(v[arm][k] for v in data) for k in BINARY},
                **{
                    k + "_ppm": round(1e6 * sum(v[arm][k] for v in data) / n)
                    for k in REAL
                },
            }
        keys = [(a, b, m) for a, b in PAIRS for m in COMPARE]
        delta = [[v[a][m] - v[b][m] for a, b, m in keys] for v in data]
        stats = grade.cluster([r["group"] for r in seq], delta)
        for (a, b, m), d, t in zip(keys, zip(*delta, strict=True), stats, strict=True):
            pairs.append(
                {
                    "group": g,
                    "arm": a,
                    "control": b,
                    "metric": m,
                    "gain": d.count(1),
                    "loss": d.count(-1),
                    **{k: t[k] for k in ("groups", "delta_ppm", "lo_ppm", "hi_ppm")},
                }
            )
    gate = []
    for arm in draw.fit.ARMS:
        signed = totals["all", arm]["oriented"]
        novel = totals["novel", arm]["oriented"]
        gain = totals["all", arm + "_count"]["oriented"] - signed
        gate.append(
            {
                "arm": arm,
                "signed": signed,
                "novel": novel,
                "count_gain": gain,
                "advance": int(signed * 2 >= 323 and novel >= 6),
                "count_first": int(gain >= 25),
            }
        )
    return dict(zip(FILES, [list(totals.values()), pairs, gate], strict=True))


def run(root, paired, refs, blind, oracle, full, published):
    old = read(root / "height_grade/protocol.json")
    cfg = read(root / draw.STUDY / "protocol.json")
    aux = read(root / (draw.STUDY + "_count") / "protocol.json")
    ns = aux.pop("reference_counts")
    if not (
        cfg == aux
        and cfg["paired"] == old["paired"] == digest(paired / "paired.json")
        and old["refs"] == digest(refs)
        and cfg["code"] == digest(Path(draw.__file__))
        and cfg["spec"] == digest(draw.fit.SPEC)
        and cfg["training"] == digest(Path(draw.fit.__file__))
        and not cfg["archives"]
    ):
        raise ValueError("Source drift")
    pop = list(grade.cohort(paired, refs))
    if ns != [
        sum(grade.structure(json.loads(ref["geometry_text"]))[0].values())
        for ref in pop
    ]:
        raise ValueError("Reference drift")
    tag = {
        "code": digest(Path(__file__)),
        "spec": cfg["spec"],
        "paired": old["paired"],
        "refs": old["refs"],
        "archives": {
            draw.STUDY: blind,
            draw.STUDY + "_count": oracle,
            "height_grade": grade.OLD["height_grade"],
        },
        "helpers": grade.pred.dec.signature(
            (
                "audit_ordered_instructions",
                "audit_realized_graphs",
                "audit_sewn_order",
                "score_rule_recovery",
                "stitch_topology",
                "cluster_plan_rules",
                "score_stitch_program",
                "score_coupled_images",
            )
        ),
    }

    def process(i, items, sig):
        return evaluate(items, pop[i - 1])

    if full:
        store.old.base.check(root / STUDY, "first")
    store.stage(root, STUDY, tag, full, published, process, tables)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "paired", "refs"):
        p.add_argument(k, type=Path)
    p.add_argument("blind")
    p.add_argument("oracle")
    for k in ("--full", "--published"):
        p.add_argument(k, action="store_true")
    run(**vars(p.parse_args()))
