"""Count the same out-of-sample commands at supplied or generated stitch addresses."""

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
from audit_ordered_instructions import annotated
from check_plan_evidence import render
from cluster_plan_rules import cluster
from direct_gather_mode import finish
from draw_port_stream import checked
from fit_stitch_address_table import config, swap, vote
from grade_typed_links import SUPPORT
from plan_conditional_links import PILOT, private
from predict_stitch_program import digest, read, record_json
from prepare_anonymous import declaration
from score_coupled_images import cohort
from score_rule_recovery import expected
from score_stitch_program import reference
from seam_fragments import signature
from stitch_topology import structure

from experiments.structure import evaluate_walk as base
from experiments.structure import paired_walk
from experiments.structure import sewn_addresses as core
from experiments.structure.study_sewn_addresses import METRICS

SPEC = Path("docs/generated-address-training.md")
MODES = ("original", "supplied", "generated")
PRED = "d619c15dc37282d6d60cbedff29cfbec63b8d84713f7efae9880c2f9fb0f111a"
AUDIT = "6b9ef80215de674c2974f17869432ebdd5a7a7eea0c584bf023dd21d3b1acb93"
DEV = "657a88f4864d2ada6908a540d7b1cc30143890209e8ba9294add98042a9d476e"
GRADE = "dd07cad05d8dc944c61b10641bb46eb1c6140d5fe96510d57500691567531e8e"


def archive(root, k, h):
    p = root / k
    base.check(p, "all")
    if digest(p / "all/done.json") != h:
        raise ValueError("Changed archive")
    index = read(p / "all/done.json")["files"]
    return lambda i: checked(p, index, i)


def transfer(teacher, student):
    dest = core.assignments(student, core.labels(teacher))
    lookup = {}
    for j, ((a, b, f), op) in enumerate(
        zip(teacher["stitches"], teacher["relations"], strict=True)
    ):
        c, z, _ = declaration(op)
        lookup[tuple(a)] = (tuple(b), f, j, (c, z))
        lookup[tuple(b)] = (tuple(a), f, j, (swap(c), z))
    given = {}
    generated = {}
    for k, (a, b, f) in enumerate(student["stitches"]):
        x, y = dest[tuple(a)], dest[tuple(b)]
        if len(x) != 1:
            if len(y) != len(x):
                raise ValueError("Inconsistent ambiguous pair")
            continue
        (u,) = x
        w, flag, j, value = lookup[u]
        if {w} != y or flag != f or j in given:
            raise ValueError("Invalid directed link")
        given[j] = declaration(teacher["relations"][j])[:2]
        generated[k] = value
    return given, generated


def add(pool, g, labels):
    for m, h in core.contexts(g).items():
        for i, levels in enumerate(paired_walk.named_keys(h)):
            if i in labels:
                c, z = labels[i]
                for j, k, rev, tie in levels:
                    if not tie:
                        pool[m][j][k].append((swap(c) if rev else c, z))


def train(root, paired):
    shadow = archive(root, "sewn_slots/predict", PRED)
    prior = archive(root, "sewn_slots/grade", AUDIT)
    pools = {
        v: {m: [defaultdict(list) for _ in range(3)] for m in core.READERS}
        for v in MODES
    }
    n = forced = ambiguous = matched = 0
    for rank, key, g in base.rows(paired, "program", 0, 10000):
        h = paired_walk.shell(g)
        y = {i: declaration(op)[:2] for i, op in enumerate(g["relations"])}
        n += len(y)
        add(pools["original"], h, y)
        if rank <= 8000:
            continue
        i = rank - 8000
        pos = prior(i)["choice"]
        if not pos:
            continue
        rec = shadow(i)
        if rec["id"] != key or rec["supplied"]["graph"] != h:
            raise ValueError("Wrong training design")
        alt = rec["proposals"][pos - 1]["graph"]
        given, generated = transfer(g, alt)
        add(pools["supplied"], h, given)
        add(pools["generated"], alt, generated)
        matched += 1
        forced += len(given)
        ambiguous += len(y) - len(given)
    print("training", n, matched, forced, ambiguous, flush=True)
    if (n, matched, forced, ambiguous) != (301662, 1345, 30357, 2536):
        raise ValueError("Changed support")
    result = {}
    for tag in MODES:
        banks = {}
        for m in core.READERS:
            bank = []
            for j, raw in enumerate(pools["original"][m]):
                extra = {} if tag == "original" else pools[tag][m][j]
                bank.append(
                    {
                        k: [[0, 0], vote(raw.get(k, []) + extra.get(k, []))]
                        for k in raw.keys() | extra.keys()
                    }
                )
            banks[m] = bank
        result[tag] = banks
    return result


def cases(root, paired, refs, pred, ids):
    dev = archive(root, "slot_development/predict", DEV)
    if not pred:
        banks = train(root, paired)
        for i in ids:
            original = dev(i)["proposals"][0]
            g = original["graph"]
            votes = {m: core.decisions(g, b)["votes"] for m, b in banks.items()}
            if votes["original"] != original["votes"]:
                raise ValueError("Unaugmented command drift")
            yield {"rank": i, "votes": votes}
    else:
        idx = read(pred / "all/done.json")["files"]
        prior = archive(root, "slot_development/grade", GRADE)
        truth = cohort(paired, refs)
        for i in ids:
            ref = truth[i - 1]
            target = annotated(
                structure(json.loads(ref["geometry_text"])),
                truth=expected(*reference(ref)),
            )
            g = dev(i)["proposals"][0]["graph"]
            old = prior(i)
            scores = {
                m: core.scores({"graph": g, "votes": v}, target)
                for m, v in checked(pred, idx, i)["votes"].items()
            }
            if scores["original"] != old["scores"]["first"] or set(scores) != set(
                MODES
            ):
                raise ValueError("Baseline drift")
            yield {
                "rank": i,
                "scores": scores,
                **{k: old[k] for k in ("unseen", "novel", "group")},
            }


def passes(d):
    return all(
        d["all", k, "role"] >= 5
        and d["all", k, "full"] >= 3
        and min(d[t, k, "full"] for t in ("unseen", "novel")) >= 0
        for k in MODES[:2]
    )


def tables(rows):
    counts = []
    pairs = []
    gate = []
    for m in core.READERS:
        d = {}
        for tag, n in SUPPORT.items():
            sub = [r for r in rows if tag == "all" or r[tag]]
            if len(sub) != n:
                raise ValueError("Cohort drift")
            data = {}
            for v in MODES:
                a = np.array([r["scores"][v][m] for r in sub])
                data[v] = (a[:, None] > np.arange(4)).astype(int)
                counts.append(
                    {
                        "support": tag,
                        "method": m,
                        "n": n,
                        "context": v,
                        **{
                            k: int(j)
                            for k, j in zip(METRICS, data[v].sum(0), strict=True)
                        },
                    }
                )
            for k, v in (
                ("supplied", "original"),
                ("generated", "original"),
                ("generated", "supplied"),
            ):
                delta = data[k] - data[v]
                ci = cluster([r["group"] for r in sub], delta)
                for metric, col, b in zip(METRICS, delta.T, ci, strict=True):
                    if k == "generated":
                        d[tag, v, metric] = int(sum(col))
                    pairs.append(
                        {
                            "support": tag,
                            "method": m,
                            "context": k,
                            "control": v,
                            "metric": metric,
                            "gain": int(sum(col > 0)),
                            "loss": int(sum(col < 0)),
                            **{
                                j: b[j]
                                for j in ("groups", "delta_ppm", "lo_ppm", "hi_ppm")
                            },
                        }
                    )
        gate.append({"method": m, "draw": int(passes(d))})
    return {
        "slotaug_counts.csv": counts,
        "slotaug_pairs.csv": pairs,
        "slotaug_gate.csv": gate,
    }


def run(root, paired, stage, refs, first, published):
    private(root)
    if (first and published) or (stage == "grade") != (refs is not None):
        raise ValueError("Invalid stage or reference access")
    study = root / "slot_augmented"
    out = study / stage
    out.mkdir(parents=True, exist_ok=True)
    ids = PILOT if first else range(1, 501)
    part = "first" if first else "all"
    stamp = {
        "code": digest(Path(__file__)),
        "spec": digest(SPEC),
        "inputs": [PRED, AUDIT, DEV],
        "helpers": signature(
            (
                "fit_stitch_address_table",
                "audit_ordered_instructions",
                "audit_seam_menus",
                "score_stitch_program",
                "score_rule_recovery",
                "cluster_plan_rules",
                "prepare_anonymous",
                "score_coupled_images",
                "probe_mate_length",
            )
        ),
        "source": config(paired),
        "core": [digest(Path(m.__file__)) for m in (base, paired_walk, core)],
    }
    pred = None
    if stage == "grade":
        pred = study / "predict"
        base.check(pred, "all")
        if (
            read(pred / "protocol.json") != stamp
            or len(read(pred / "all/done.json")["files"]) != 500
        ):
            raise ValueError("Invalid predictions")
        stamp.update(
            pred=digest(pred / "all/done.json"),
            refs=digest(refs),
            grade=GRADE,
        )
    stream = cases(root, paired, refs, pred, ids)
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
        obj = {**r, "source": source}
        if j % 100 == 0:
            print(stage, j, flush=True)
        if published or not first and j in PILOT:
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
    for key in ("root", "paired"):
        p.add_argument(key, type=Path)
    p.add_argument("stage", choices=("predict", "grade"))
    p.add_argument("--refs", type=Path)
    p.add_argument("--first", action="store_true")
    p.add_argument("--published", action="store_true")
    run(**vars(p.parse_args()))
