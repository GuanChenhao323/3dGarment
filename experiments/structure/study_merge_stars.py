"""Compare intact and assembled three-source proposals without reference-based selection."""

import argparse
import json
from pathlib import Path

from check_plan_evidence import render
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
from seam_fragments import signature
from stitch_topology import structure

from experiments.structure import evaluate_walk as base
from experiments.structure import merge_stars as core
from sewable.gen.stitch_program import compact

SPEC = Path("docs/merge-stars.md")
PLANS = "657a88f4864d2ada6908a540d7b1cc30143890209e8ba9294add98042a9d476e"
GROUPS = "dd07cad05d8dc944c61b10641bb46eb1c6140d5fe96510d57500691567531e8e"


def index(folder, seal):
    if digest(folder / "all/done.json") != seal:
        raise ValueError("Unknown input")
    base.check(folder, "all")
    return read(folder / "all/done.json")["files"]


def stars(item):
    sizes = {p["name"]: len(p["edges"]) for p in item["panels"]}
    if len(sizes) != len(item["panels"]):
        raise ValueError("Duplicate panel")
    return core.extract((sizes, item["stitches"]))


def execute(val, adr, root, ids):
    draw = adr / "inputs/generated"
    plan = root / "slot_development/predict"
    baseline = index(plan, PLANS)
    cases, texts, seal = answers(val.parent / "paired", val, False)
    if seal != DEVELOPMENT or digest(draw / "all/done.json") != DRAW:
        raise ValueError("Wrong drawings")
    _, idx = inputs(draw, "all", "project_stitch_addresses")

    def pair(i):
        d = checked(draw, idx, i)
        if cases[i - 1]["design_id"] != d["design"]:
            raise ValueError("Design drift")
        return {
            a: stars(json.loads(texts[a][i - 1]))
            for a in ("program", "geometry")
            if "invalid" not in d["drawings"][a]
        }

    for i in ids:
        j = i % 500 + 1
        joint = stars(checked(plan, baseline, i)["proposals"][0]["graph"])
        record = {"rank": i, "input": baseline[f"case_{i:03d}.json"]}
        for mode, k in (("same", i), ("shift", j)):
            drafts = {"joint": joint, **pair(k)}
            picks, stop = core.enumerate_choices(drafts)
            graphs = {a: core.assemble(v) for a, v in drafts.items()}
            if not stop:
                outputs = {compact(core.restore(drafts, pick)) for pick in picks}
                if not all(compact(g) in outputs for g in graphs.values()):
                    raise ValueError("Missing source")
            record[mode] = {
                "graphs": graphs,
                "picks": picks,
                "stop": stop,
                "other": k,
                "draw": idx[f"case_{k:03d}.json"],
            }
        yield record


def grade(val, adr, refs, root, paired, pred, ids):
    prev = root / "slot_development/grade"
    groups = index(prev, GROUPS)
    plans = index(root / "slot_development/predict", PLANS)
    _, idx = inputs(adr / "inputs/generated", "all", "project_stitch_addresses")
    truth = cohort(paired, refs)
    original = cohort(val.parent / "paired", refs)
    files = read(pred / "all/done.json")["files"]
    for i in ids:
        row = checked(pred, files, i)
        info = checked(prev, groups, i)
        ref = truth[i - 1]
        if row["input"] != plans[f"case_{i:03d}.json"] or any(
            ref[k] != original[i - 1][k] for k in ("design_id", "garment_id", "images")
        ):
            raise ValueError("Source drift")
        target = structure(json.loads(ref["geometry_text"]))
        result = {
            "rank": i,
            **{k: info[k] for k in ("novel", "unseen", "group")},
            "input": files[f"case_{i:03d}.json"],
        }
        for mode, k in (("same", i), ("shift", i % 500 + 1)):
            r = row[mode]
            if r["other"] != k or r["draw"] != idx[f"case_{k:03d}.json"]:
                raise ValueError("Unpaired drawing")
            drafts = {a: core.extract(g) for a, g in r["graphs"].items()}
            result[mode] = {
                "stop": r["stop"],
                **core.measure(drafts, r["picks"], target),
            }
        yield result


def tables(rows):
    totals = []
    gains = {}
    for tag, n in SUPPORT.items():
        sub = [r for r in rows if tag == "all" or r[tag]]
        if len(sub) != n:
            raise ValueError("Missing cohort")
        for mode in ("same", "shift"):
            group = [r[mode] for r in sub]
            rec = {
                "support": tag,
                "sources": mode,
                "n": n,
                "truncated": sum(x["stop"] for x in group),
            }
            for kind in ("intact", "union", "support"):
                for k in group[0][kind]:
                    rec[kind + "_" + k] = sum(x[kind][k] for x in group)
            for k in ("graph", "sewn", "exact"):
                added = sum(x["union"][k] > x["intact"][k] for x in group)
                if added != rec["union_" + k] - rec["intact_" + k]:
                    raise ValueError("Intact loss")
                gains[tag, mode, k] = added
                rec["added_" + k] = added
            totals.append(rec)
    ok = all(
        gains[t, "same", k] >= v and gains[t, "same", k] > gains[t, "shift", k]
        for t, k, v in (("novel", "graph", 4), ("unseen", "sewn", 3))
    )
    return {"mergestars_counts.csv": totals, "mergestars_gate.csv": [{"draw": int(ok)}]}


def run(val, adr, root, paired, stage, refs, first, published):
    private(root)
    if (first and published) or (stage == "grade") != (refs is not None):
        raise ValueError("Invalid stage or reference access")
    study = root / "merge_stars"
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
        "implementation": [digest(Path(m.__file__)) for m in (base, core)],
        "plans": PLANS,
        "paired": digest(paired / "paired.json"),
        "helpers": signature(
            (
                "stitch_topology",
                "ordered_drawings",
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
            pred=digest(pred / "all/done.json"), refs=digest(refs), groups=GROUPS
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
