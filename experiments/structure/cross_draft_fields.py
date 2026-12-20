"""Factor inter-draft correspondence and numerical overrides on Joint's first graph."""

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
from check_plan_evidence import render
from cluster_plan_rules import cluster
from compare_vertex_transfer import inputs
from direct_gather_mode import finish
from draw_port_stream import checked
from grade_typed_links import SUPPORT
from paired_endpoint import DEVELOPMENT
from paired_program_peers import DRAW
from plan_conditional_links import private
from predict_stitch_program import digest, read, record_json
from project_stitch_addresses import answers
from score_coupled_images import cohort
from score_rule_recovery import expected
from score_stitch_program import reference
from seam_fragments import signature
from stitch_topology import structure

from experiments.structure import cross_draft_contact as prior
from experiments.structure import evaluate_walk as base
from experiments.structure import sewn_addresses as core
from experiments.structure.study_merge_stars import GROUPS, index
from sewable.gen.stitch_program import compact

SPEC = Path("docs/cross-draft-fields.md")
PRED = "5a88207ece095548b59f2d7f9b4e21231e22027e6838c6fb9dda614310492e34"
GRADE = "58d0b622452bd10899a6e2a59b9092eca13258e9d9596a23b00591a0a5f8bc89"
MODES = ("pooled", "gated", "port", "rotated")
FIELDS = ("whole", "role", "amount")
METHODS = ("ordinal",) + tuple(m + "_" + f for m in MODES for f in FIELDS)


def blocks(g):
    grouped = defaultdict(list)
    for pos, (a, b, flip) in enumerate(g["stitches"]):
        if a[0] == b[0]:
            continue
        rev = a[0] > b[0]
        (p, i), (q, j) = (b, a) if rev else (a, b)
        grouped[p, q].append((i, j, flip, pos, rev))
    out = {}
    for (p, q), row in sorted(grouped.items()):
        row.sort()
        right = sorted(r[1] for r in row)
        if len({r[0] for r in row}) != len(row) or len(set(right)) != len(row):
            raise ValueError("Duplicate interface port")
        key = (p, q, tuple((right.index(r[1]), r[2]) for r in row))
        out[key] = [(r[3], r[4]) for r in row]
    return out


def flip(v, rev):
    return [v[0], v[1] ^ int(rev), v[2]] if v else 0


def pool(objects):
    groups = defaultdict(list)
    for i, obj in sorted(objects.items()):
        for key, indices in blocks(obj).items():
            vector = [flip(obj["relations"][pos], rev) for pos, rev in indices]
            groups[key].append((i, vector))
    result = defaultdict(dict)
    for key, items in groups.items():
        for (i, v), (j, w) in zip(items, items[1:] + items[:1], strict=True):
            result[i][key] = (v, j, w)
    return result


def role(op):
    return op[:2] if op else 0


def policies(item, bank):
    graph = item["graph"]
    orig = item["votes"]["ordinal"]["ops"]
    pooled = item["votes"]["emission"]["ops"]
    target = {m: list(orig) for m in MODES}
    target["pooled"] = pooled
    donors = []
    for key, indices in blocks(graph).items():
        if key not in bank:
            continue
        v, j, w = bank[key]
        donors.append([key, j])
        for (k, rev), a, b in zip(indices, v, w, strict=True):
            target["gated"][k] = pooled[k]
            target["port"][k] = flip(a, rev)
            target["rotated"][k] = flip(b, rev)
    result = {"ordinal": orig}
    for m, values in target.items():
        result[m + "_whole"] = values
        for f in ["role", "amount"]:
            result[m + "_" + f] = [
                y if (role(x) == role(y)) == (f == "amount") else x
                for x, y in zip(orig, values, strict=True)
            ]
    return result, donors


def execute(val, adr, root, ids):
    prev = root / "cross_draft_contact_v2/execute"
    files = index(prev, PRED)
    draw = adr / "inputs/generated"
    cases, texts, seal = answers(val.parent / "paired", val, False)
    if seal != DEVELOPMENT or digest(draw / "all/done.json") != DRAW:
        raise ValueError("Wrong drawings")
    _, idx = inputs(draw, "all", "project_stitch_addresses")
    bank = pool(
        {
            i: json.loads(texts["program"][i - 1])
            for i in range(1, 501)
            if "invalid" not in checked(draw, idx, i)["drawings"]["program"]
        }
    )
    for i in ids:
        record = checked(prev, files, i)
        name = f"case_{i:03d}.json"
        if (
            record["source_drawing"] != idx[name]
            or cases[i - 1]["design_id"] != checked(draw, idx, i)["design"]
        ):
            raise ValueError("Wrong draft")
        commands, source = policies(record["first"], bank[i])
        yield {"rank": i, "input": files[name], "commands": commands, "donors": source}


def grade(val, adr, refs, root, paired, pred, ids):
    src = root / "cross_draft_contact_v2/execute"
    prev = root / "cross_draft_contact_v2/grade"
    groups = root / "slot_development/grade"
    plans = index(src, PRED)
    scores = index(prev, GRADE)
    strata = index(groups, GROUPS)
    cfg = read(prev / "protocol.json")
    if cfg["refs"] != digest(refs) or cfg["paired"] != digest(paired / "paired.json"):
        raise ValueError("Cohort drift")
    files = read(pred / "all/done.json")["files"]
    truth = cohort(paired, refs)
    for i in ids:
        name = f"case_{i:03d}.json"
        v = checked(pred, files, i)
        old = checked(prev, scores, i)
        group = checked(groups, strata, i)
        graph = checked(src, plans, i)["first"]["graph"]
        if (
            old["input"] != plans[name]
            or v["input"] != plans[name]
            or any(group[k] != old[k] for k in ("novel", "unseen"))
        ):
            raise ValueError("Unpaired graph")
        ref = truth[i - 1]
        target = core.rings(
            core.annotated(
                structure(json.loads(ref["geometry_text"])),
                truth=expected(*reference(ref)),
            ),
            True,
        )
        shape = core.structure(graph)
        memo = {}
        levels = {}
        changed = {}
        for m in METHODS:
            values = v["commands"][m]
            key = compact(values)
            if key not in memo:
                memo[key] = core.match(
                    core.rings(core.annotated(shape, ops=values), True), target
                )
            levels[m] = memo[key]
            changed[m] = sum(
                x != y for x, y in zip(v["commands"]["ordinal"], values, strict=True)
            )
        if (
            levels["ordinal"] != old["levels"]["ordinal"]
            or levels["pooled_whole"] != old["levels"]["emission"]
            or levels["ordinal"] != group["scores"]["first"]["ordinal"]
        ):
            raise ValueError("Changed baseline")
        for m in MODES:
            if (
                min(3, levels[m + "_role"]) != min(3, levels[m + "_whole"])
                or min(3, levels[m + "_amount"]) != min(3, levels["ordinal"])
                or changed[m + "_whole"]
                != changed[m + "_amount"] + changed[m + "_role"]
            ):
                raise ValueError("Field partition failed")
        yield {
            "rank": i,
            "input": files[name],
            "levels": levels,
            "changed": changed,
            **{k: group[k] for k in ("group", "unseen", "novel")},
        }


def tables(rows):
    totals = []
    pairs = []
    rescue = []
    result = {}
    for tag, n in SUPPORT.items():
        sub = [r for r in rows if tag == "all" or r[tag]]
        if len(sub) != n:
            raise ValueError("Missing cases")
        marks = {}
        for m in METHODS:
            y = np.array([r["levels"][m] for r in sub])
            flags = (y[:, None] >= np.arange(1, 5)).astype(int)
            marks[m] = flags
            rec = {
                "support": tag,
                "method": m,
                "n": n,
                "changed": sum(r["changed"][m] for r in sub),
                "designs": sum(r["changed"][m] > 0 for r in sub),
                **dict(
                    zip(
                        ("order", "kind", "direction", "full"),
                        map(int, flags.sum(0)),
                        strict=True,
                    )
                ),
            }
            totals.append(rec)
            result[tag, m] = rec
        for m in METHODS[1:]:
            for ref in ["ordinal", "rotated_role"] if m == "port_role" else ["ordinal"]:
                d = (marks[m] - marks[ref])[:, 1:]
                for k, col, ci in zip(
                    ("kind", "direction", "full"),
                    d.T,
                    cluster([r["group"] for r in sub], d),
                    strict=True,
                ):
                    pairs.append(
                        {
                            "support": tag,
                            "method": m,
                            "baseline": ref,
                            "metric": k,
                            "gain": int((col > 0).sum()),
                            "loss": int((col < 0).sum()),
                            **{
                                q: ci[q]
                                for q in ("groups", "delta_ppm", "lo_ppm", "hi_ppm")
                            },
                        }
                    )
        lost = marks["ordinal"][:, 3] > marks["pooled_whole"][:, 3]
        a = marks["pooled_role"][:, 3].astype(bool)
        b = marks["gated_whole"][:, 3].astype(bool)
        rescue.append(
            {
                "support": tag,
                "lost": int(lost.sum()),
                "field_only": int((lost & a & ~b).sum()),
                "gate_only": int((lost & ~a & b).sum()),
                "both": int((lost & a & b).sum()),
                "neither": int((lost & ~a & ~b).sum()),
                "port_role": int((lost & (marks["port_role"][:, 3] > 0)).sum()),
            }
        )
    x = result["all", "port_role"]
    z = result["all", "ordinal"]
    proceed = (
        x["full"] >= z["full"] + 3
        and x["full"] > result["all", "rotated_role"]["full"]
        and x["direction"] >= z["direction"]
        and all(
            result[t, "port_role"]["full"] >= result[t, "ordinal"]["full"]
            for t in ("unseen", "novel")
        )
    )
    return {
        "crossfields_counts.csv": totals,
        "crossfields_pairs.csv": pairs,
        "crossfields_rescue.csv": rescue,
        "crossfields_gate.csv": [{"draw": int(proceed)}],
    }


def run(val, adr, root, paired, stage, refs, first, published):
    private(root)
    if (first and published) or (stage == "grade") != (refs is not None):
        raise ValueError("Invalid stage or reference access")
    study = root / "cross_draft_fields"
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
        "implementation": [digest(Path(m.__file__)) for m in (base, core, prior)],
        "plans": PRED,
        "paired": digest(paired / "paired.json"),
        "helpers": signature(
            (
                "stitch_topology",
                "cluster_plan_rules",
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
            pred=digest(pred / "all/done.json"),
            refs=digest(refs),
            groups=GROUPS,
            previous=GRADE,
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
