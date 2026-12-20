"""Cross-draft seam transfer without reference-based selection at prediction time."""

import argparse
import json
import math
from collections import Counter, defaultdict
from pathlib import Path
from statistics import median

from check_plan_evidence import render
from compare_vertex_transfer import inputs
from direct_gather_mode import finish
from draw_port_stream import checked
from grade_typed_links import SUPPORT
from paired_endpoint import DEVELOPMENT
from paired_program_peers import DRAW, rebind
from plan_conditional_links import private
from predict_stitch_program import digest, read, record_json
from probe_mate_length import curve
from project_stitch_addresses import answers
from score_coupled_images import cohort
from score_rule_recovery import expected
from score_stitch_program import reference
from seam_fragments import signature
from stitch_topology import structure
from trace_paired_policy_disagreement import operations

from experiments.structure import evaluate_walk as base
from experiments.structure import order_command_distance as cost
from experiments.structure import sewn_addresses as core
from experiments.structure.describe_order_errors import SEALED
from experiments.structure.study_merge_stars import index
from sewable.gen.stitch_program import compact, expand

SPEC = Path("docs/cross-draft-contact.md")
METHODS = ("emission", "length")
ALL = ("ordinal", *METHODS, "emission_shift", "length_shift")


def pooled(p, q, left, right):
    if not math.isfinite(left + right) or min(left, right) < 0:
        raise ValueError("Bad material length")
    if min(left, right) < 0.1:
        return None
    if abs(left - right) <= 1:
        return 0
    ratio = max(left, right) / min(left, right)
    donor = p if left > right else q
    return ["ease", donor, ratio - 1] if ratio < 1.1 else ["gather", donor, ratio]


def uniform(rows):
    if not rows:
        raise ValueError("Empty interface")
    states = {(v[0], v[1]) if v else None for v in rows}
    if len(states) > 1:
        return None
    if not rows[0]:
        return 0
    return [*rows[0][:2], median(v[2] for v in rows)]


def contacts(obj):
    panels = {v["name"]: v for v in obj["panels"]}
    groups = defaultdict(list)
    totals = defaultdict(Counter)
    for (a, b, _), v in zip(obj["stitches"], obj["relations"], strict=True):
        if a[0] == b[0]:
            continue
        key = tuple(sorted((a[0], b[0])))
        groups[key].append([v[0], (a, b)[v[1]][0], v[2]] if v else 0)
        for p, i in (a, b):
            totals[key][p] += float(curve(panels[p], i).length())
    result = {m: {} for m in METHODS}
    for k, values in groups.items():
        p, q = k
        for m, t in (
            ("emission", uniform(values)),
            ("length", pooled(p, q, totals[k][p], totals[k][q])),
        ):
            if t is not None:
                result[m][k] = t
    return result


def rotate(bank):
    result = defaultdict(list)
    for m in METHODS:
        groups = defaultdict(list)
        for i, r in sorted(bank.items()):
            for k, v in r[m].items():
                groups[k].append((i, v))
        for key, items in sorted(groups.items()):
            for (i, v), (j, w) in zip(items, items[1:] + items[:1], strict=True):
                result[i].append([m, *key, v, j, w])
    return result


def transfer(plan, signals):
    fields = defaultdict(dict)
    for m, p, q, v, _, w in signals:
        if not p < q or (p, q) in fields[m]:
            raise ValueError("Duplicate or unordered input")
        fields[m][p, q] = v
        fields[m + "_shift"][p, q] = w
    baseline = plan["votes"]["ordinal"]["ops"]
    votes = {"ordinal": {"ops": baseline}}
    available = Counter()
    for m in ALL[1:]:
        out = []
        for (a, b, _), v in zip(plan["graph"]["stitches"], baseline, strict=True):
            pair = (a[0], b[0])
            key = tuple(sorted(pair))
            if key in fields[m]:
                available[m] += 1
                s = fields[m][key]
                v = [s[0], pair.index(s[1]), s[2]] if s else 0
            out.append(v)
        votes[m] = {"ops": out}
    return {"graph": plan["graph"], "votes": votes}, dict(available)


def execute(val, adr, root, ids):
    draw = adr / "inputs/generated"
    folder = root / "degree_coverage/predict"
    files = index(folder, cost.PRED)
    cases, texts, seal = answers(val.parent / "paired", val, False)
    if seal != DEVELOPMENT or digest(draw / "all/done.json") != DRAW:
        raise ValueError("Wrong drawings")
    _, idx = inputs(draw, "all", "project_stitch_addresses")
    bank = {}
    for i in range(1, 501):
        d = checked(draw, idx, i)
        if cases[i - 1]["design_id"] != d["design"]:
            raise ValueError("Rank mismatch")
        item = d["drawings"]["program"]
        if "invalid" in item:
            continue
        obj = json.loads(texts["program"][i - 1])
        raw = operations(item, "emitted")
        v = obj.pop("relations")
        if rebind(obj, raw) != raw or rebind(obj, expand(obj, v)) != raw:
            raise ValueError("Emission drift")
        obj["relations"] = v
        bank[i] = contacts(obj)
    signals = rotate(bank)
    for i in ids:
        name = f"case_{i:03d}.json"
        first = checked(folder, files, i)["outputs"]["original"]["items"][0]["plan"]
        draft, support = transfer(first, signals[i])
        yield {
            "rank": i,
            "plan": files[name],
            "source_drawing": idx[name],
            "invalid": int(i not in bank),
            "signals": signals[i],
            "first": draft,
            "support": support,
        }


def verify_map(source, target, pairs):
    # The structural check retains an isolated (-1) node for an unsewn panel.
    left = {u: t for part in core.rings(source, True) for u, t in part.items()}
    right = {u: t for part in core.rings(target, True) for u, t in part.items()}
    mapping = {tuple(x): tuple(y) for x, y in pairs}
    if (
        set(mapping) != set(left)
        or set(mapping.values()) != set(right)
        or len(pairs) != len(mapping)
        or len(mapping) != len(right)
    ):
        raise ValueError("Invalid correspondence")
    for u, (nxt, mate, label, _) in left.items():
        if (mapping[nxt], mapping[mate] if mate is not None else None, label) != right[
            mapping[u]
        ][:3]:
            raise ValueError("Invalid cyclic map")
    return mapping


def witness(plan, signals, z, target):
    item, _ = transfer(plan, signals)
    mapping = verify_map(core.policy(item, "ordinal"), target, z["map"])
    bad = {tuple(a) for a in z["bad"]}
    base_ops = core.policy(item, "ordinal")[1]
    named = core.policy(plan, "named")[1]
    out = {}
    for method in ALL:
        counts = Counter()
        for u, (v, f, op) in sorted(core.policy(item, method)[1].items()):
            if u > v:
                continue
            y, flip, t = target[1][mapping[u]]
            if y != mapping[v] or flip != f:
                raise ValueError("Wrong partner")
            before = base_ops[u][2]
            both = t[0] not in (before[0], named[u][2][0])
            if both != (u in bad):
                raise ValueError("Witness drift")
            a = core.quality(before, t)
            b = core.quality(op, t)
            counts.update(
                {
                    "seams": 1,
                    "both_wrong": int(both),
                    "fixed_both": int(both and b >= 2),
                    "ease": int(t[0] == "ease"),
                    "ease_missed": int(t[0] == "ease" and b < 2),
                    "changed": int(before != op),
                }
            )
            for k, level in cost.LEVEL.items():
                counts[k + "_wrong"] += int(b < level)
                counts[k + "_fix"] += int(a < level <= b)
                counts[k + "_loss"] += int(b < level <= a)
        out[method] = dict(counts)
    return out


def grade(val, adr, refs, root, paired, pred, ids):
    folder = root / "degree_coverage/predict"
    plans = index(folder, cost.PRED)
    old = root / "order_command_distance"
    idx = index(old, SEALED)
    prior = read(old / "protocol.json")
    if prior["refs"] != digest(refs) or prior["paired"] != digest(
        paired / "paired.json"
    ):
        raise ValueError("Wrong cohort")
    files = read(pred / "all/done.json")["files"]
    truth = cohort(paired, refs)
    other = cohort(val.parent / "paired", refs)
    for i in ids:
        r = checked(pred, files, i)
        row = checked(old, idx, i)
        name = f"case_{i:03d}.json"
        if plans[name] != r["plan"] or any(
            other[i - 1][k] != truth[i - 1][k]
            for k in ("design_id", "garment_id", "images")
        ):
            raise ValueError("Different image")
        ref = truth[i - 1]
        target = cost.annotated(
            structure(json.loads(ref["geometry_text"])), truth=expected(*reference(ref))
        )
        refparts = core.rings(target, True)
        items = checked(folder, plans, i)["outputs"]
        first = items["original"]["items"][0]["plan"]
        if transfer(first, r["signals"]) != (r["first"], r["support"]):
            raise ValueError("Inconsistent commands")
        levels = {
            m: core.match(core.rings(core.policy(r["first"], m), True), refparts)
            for m in ALL
        }
        if len({v > 0 for v in levels.values()}) != 1:
            raise ValueError("Order drift")
        audit = {}
        if row["results"]:
            z = row["results"]["switch"]["kind"]
            audit = witness(
                items[z["mode"]]["items"][z["index"]]["plan"], r["signals"], z, target
            )
        yield {
            "rank": i,
            "input": files[name],
            "levels": levels,
            "witness": audit,
            "seams": len(first["graph"]["stitches"]),
            **{k: row[k] for k in ("unseen", "novel")},
            **{k: r[k] for k in ("support", "invalid")},
        }


def tables(rows):
    counts = []
    checks = []
    index = {}
    for tag, n in SUPPORT.items():
        sub = [r for r in rows if tag == "all" or r[tag]]
        if len(sub) != n:
            raise ValueError("Wrong support")
        for m in ALL:
            rec = {
                "support": tag,
                "method": m,
                "n": n,
                "aux_rejected": sum(r["invalid"] for r in sub),
                "seams": sum(r["seams"] for r in sub),
                "covered": sum(r["support"].get(m, 0) for r in sub),
                "affected_designs": sum(m in r["support"] for r in sub),
            }
            for k, v in {"order": 1, **cost.LEVEL}.items():
                pairs = [
                    (r["levels"]["ordinal"] >= v, r["levels"][m] >= v) for r in sub
                ]
                rec[k] = sum(b for a, b in pairs)
                rec[k + "_gain"] = pairs.count((False, True))
                rec[k + "_loss"] = pairs.count((True, False))
            counts.append(rec)
            index[tag, m] = rec
            t = Counter()
            seen = 0
            for r in sub:
                if r["witness"]:
                    seen += 1
                    t.update(r["witness"][m])
            checks.append(
                {
                    "support": tag,
                    "method": m,
                    "n": n,
                    "order": seen,
                    **dict(sorted(t.items())),
                }
            )
            if tag == "novel" and (seen, t["seams"], t["both_wrong"]) != (9, 457, 97):
                raise ValueError("Prior error denominator changed")
    b = index["all", "ordinal"]
    if [b[k] for k in ("order", "kind", "direction", "full")] != [301, 174, 168, 110]:
        raise ValueError("Baseline drift")
    gates = []
    for m in METHODS:
        x = index["all", m]
        yes = (
            x["full"] >= b["full"] + 3
            and x["full"] > index["all", m + "_shift"]["full"]
            and x["direction"] >= b["direction"]
            and all(
                index[tag, m]["full"] >= index[tag, "ordinal"]["full"]
                for tag in ("unseen", "novel")
            )
        )
        gates.append({"method": m, "draw": int(yes)})
    return {
        "crosscontact_counts.csv": counts,
        "crosscontact_witness.csv": checks,
        "crosscontact_gate.csv": gates,
    }


def run(val, adr, root, paired, stage, refs, first, published):
    private(root)
    if (first and published) or (stage == "grade") != (refs is not None):
        raise ValueError("Invalid stage or reference access")
    study = root / "cross_draft_contact_v2"
    out = study / stage
    out.mkdir(parents=True, exist_ok=True)
    ids = range(1, 9) if first else range(1, 501)
    part = "first" if first else "all"
    stamp = {
        "code": digest(Path(__file__)),
        "spec": digest(SPEC),
        "draw": DRAW,
        "validation": DEVELOPMENT,
        "engine": [
            digest(Path("sewable", k))
            for k in ("gen/stitch_program.py", "eval/metrics.py", "eval/sewability.py")
        ],
        "implementation": [digest(Path(m.__file__)) for m in (base, core, cost)],
        "plans": cost.PRED,
        "paired": digest(paired / "paired.json"),
        "helpers": signature(
            (
                "stitch_topology",
                "probe_mate_length",
                "paired_program_peers",
                "audit_ordered_instructions",
                "score_rule_recovery",
                "score_stitch_program",
                "project_stitch_addresses",
                "score_coupled_images",
                "draw_port_stream",
                "compare_vertex_transfer",
            )
        ),
    }
    if stage == "execute":
        stream = execute(val, adr, root, ids)
    else:
        pred = study / "execute"
        base.check(pred, "all")
        if (
            read(pred / "protocol.json") != stamp
            or len(read(pred / "all/done.json")["files"]) != 500
        ):
            raise ValueError("Prediction seal")
        stamp.update(
            pred=digest(pred / "all/done.json"), refs=digest(refs), groups=SEALED
        )
        stream = grade(val, adr, refs, root, paired, pred, ids)
    if first:
        record_json(out / "protocol.json", stamp)
    else:
        base.check(out, "first")
        if read(out / "protocol.json") != stamp:
            raise ValueError("Protocol drift")
    if published:
        base.check(out, "all")
    source = digest(out / "protocol.json")
    rows = []
    saved = {}
    for j, r in zip(ids, stream, strict=True):
        if j != r["rank"]:
            raise ValueError("Rank mismatch")
        path = out / f"case_{j:03d}.json"
        obj = json.loads(compact({**r, "source": source}))
        if j % 100 == 0:
            print(stage, j, flush=True)
        if published or not first and j in range(1, 9):
            if read(path) != obj:
                raise ValueError("Case drift")
        else:
            record_json(path, obj)
        saved[path.name] = digest(path)
        if stage == "grade":
            rows.append(r)
    extra = tables(rows) if rows and not first else {}
    if not published:
        finish(out, part, saved, extra)
    for k, v in extra.items():
        f = out / part / k
        if (
            render(v) != f.read_bytes()
            or published
            and f.read_bytes() != Path("reports", k).read_bytes()
        ):
            raise ValueError("Summary drift")
        print(k, digest(f))
    print(stage, part, digest(out / part / "done.json"), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("val", "adr", "root", "paired"):
        p.add_argument(key, type=Path)
    p.add_argument("stage", choices=("execute", "grade"))
    p.add_argument("--refs", type=Path)
    p.add_argument("--first", action="store_true")
    p.add_argument("--published", action="store_true")
    run(**vars(p.parse_args()))
