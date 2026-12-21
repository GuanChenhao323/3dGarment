"""Audit named contact and role support, separating the target from S42 generation."""

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

import torch
from audit_ordered_instructions import annotated
from audit_realized_graphs import named
from check_plan_evidence import render
from direct_gather_mode import finish
from draw_port_stream import checked
from plan_conditional_links import PILOT, private
from predict_stitch_program import digest, read, record_json
from score_coupled_images import cohort
from stitch_topology import structure

from experiments.structure import check_visual_seam_votes as check
from experiments.structure import panel_source_limit as limit
from sewable.gen.stitch_program import compact

g = check.g
base = g.base
STUDY = "incident_support"
SPEC = Path("docs/incident-support.md")
ORDER = ("roster", "pair", "count", "kind", "directed")
FIRST = ("size", *ORDER, "pass")
KINDS = ("seam_equal", "ease", "gather")


def protocol(features, paired, refs):
    return {
        "code": digest(Path(__file__)),
        "spec": digest(SPEC),
        "grade": check.FULL,
        "limit": digest(Path(limit.__file__)),
        "parent": g.protocol(features, paired, refs),
        "train": digest(paired / "program.train.jsonl"),
    }


def bundles(anno):
    sizes, links = anno
    out = defaultdict(list)
    for (p, i), (v, _, mark) in links.items():
        q, j = v
        if (p, i) > (q, j):
            continue
        kind, donor = mark[:2]
        code = KINDS.index(kind)
        val = 0 if code == 0 else 2 * code - 1 + int(p != q and not donor)
        out[p, q].append(val)
    if 2 * sum(map(len, out.values())) != len(links):
        raise ValueError("Lost seam")
    return tuple(sorted(sizes)), {k: tuple(sorted(v)) for k, v in out.items()}


def fields(roster, labels):
    result = {"roster": {tuple(sorted(roster))}, "panel": set(roster)}
    for k in ("pair", "count", "kind", "directed"):
        values = {}
        for (a, b), v in labels.items():
            values[a, b] = {
                "pair": 1,
                "count": len(v),
                "kind": tuple((x + 1) // 2 for x in v),
                "directed": v,
            }[k]
        result[k] = set(values.items())
        neighbors = {p: [] for p in roster}
        for (a, b), v in values.items():
            neighbors[a].append((b, v))
            if a != b:
                neighbors[b].append((a, v))
        result["panel_" + k] = {(p, tuple(sorted(v))) for p, v in neighbors.items()}
    return result


def training(paired, n):
    for i, _, obj in base.rows(paired, "program", 0, n):
        yield i, bundles(annotated(structure(obj), ops=obj["relations"]))


def bank(paired, n):
    table = defaultdict(Counter)
    for _, pair in training(paired, n):
        for k, units in fields(*pair).items():
            table[k].update(units)
    if sum(table["roster"].values()) != n:
        raise ValueError("Training mismatch")
    return table


def score(truth, predicted, table):
    out = {}
    a = fields(*truth)
    b = fields(*predicted)
    for k, units in a.items():
        counts = [table[k][x] for x in units]
        extra = b[k] - units
        missing = units - b[k]
        out[k] = {
            "target": len(units),
            "pred": len(b[k]),
            "hit": len(units & b[k]),
            "absent": counts.count(0),
            "rare": sum(c < 5 for c in counts),
            "miss_supported": sum(table[k][x] > 0 for x in missing),
            "miss_absent": sum(table[k][x] == 0 for x in missing),
            "supported": int(all(counts)),
            "common": int(all(c >= 5 for c in counts)),
            "exact": int(not extra and not missing),
        }
    first = (
        "size"
        if len(truth[0]) != len(predicted[0])
        else next((k for k in ORDER if not out[k]["exact"]), "pass")
    )
    return first, out


def rows(features, root, paired, refs, ids):
    table = bank(paired, 10000)
    src = g.sp.sources(features, root, paired)
    archive = g.sp.verify(root / g.STUDY, check.FULL)
    if read(archive[0] / "protocol.json") != g.protocol(features, paired, refs):
        raise ValueError("S42 changed")
    originals = g.sp.verify(root / g.sp.STUDY, g.DRAW)
    truth = cohort(paired, refs)
    for i in ids:
        row = checked(*archive, i)
        key = f"case_{i:03d}.json"
        proof = checked(*originals, i)
        head, _, _, files, whole = g.sp.case(src, i)
        plan = whole["partners"]
        if (
            row["input"] != originals[1][key]
            or proof["input"] != files
            or head != row["head"]
        ):
            raise ValueError("Wrong plan")
        ref = truth[i - 1]
        target = annotated(
            structure(json.loads(ref["geometry_text"])),
            truth=g.old.expected(*g.old.reference(ref)),
        )
        candidate = annotated(named(plan), ops=plan["operations"])
        tag, z = score(bundles(target), bundles(candidate), table)
        necessary = limit.unordered(
            limit.incident(candidate[1]), limit.incident(target[1])
        )
        if row["scores"]["program"]["full_rule"] > necessary:
            raise ValueError("Invalid incidence")
        yield {
            "rank": i,
            "input": [archive[1][key], files[-1]],
            "first": tag,
            "scores": z,
            "incidence": int(necessary),
            **{k: row[k] for k in ("unseen", "novel", "group")},
        }


def tables(rows):
    coverage = []
    first = []
    for scope, n in g.TAGS.items():
        group = [x for x in rows if scope == "all" or x[scope]]
        if len(group) != n:
            raise ValueError("Wrong count")
        for k in group[0]["scores"]:
            block = [x["scores"][k] for x in group]
            coverage.append(
                {
                    "scope": scope,
                    "scale": k,
                    "n": n,
                    **{field: sum(x[field] for x in block) for field in block[0]},
                }
            )
        count = Counter(x["first"] for x in group)
        incidence = sum(x["incidence"] for x in group)
        if incidence != {"all": 118, "unseen": 4, "novel": 0}[scope]:
            raise ValueError("Changed S46 condition")
        first.append(
            {
                "scope": scope,
                "n": n,
                **{k: count[k] for k in FIRST},
                "incidence": incidence,
            }
        )
    return {"incident_support.csv": coverage, "incident_first.csv": first}


def run(features, root, paired, refs, first, published):
    private(root)
    torch.set_num_threads(1)
    if first and published:
        raise ValueError("Full replay only")
    out = root / STUDY
    out.mkdir(exist_ok=True)
    stamp = protocol(features, paired, refs)
    if first:
        bank(paired, 128)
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
        if i % 25 == 0:
            print(i, flush=True)
    if not any(r["scores"] for r in result):
        raise ValueError("No parent")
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
