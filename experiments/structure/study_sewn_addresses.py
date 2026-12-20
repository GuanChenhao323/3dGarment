"""Fixed-order address intervention on out-of-sample training predictions."""

import argparse
from collections import Counter
from pathlib import Path

import numpy as np
from audit_bundle_counts import vocabulary
from audit_sewn_order import sewn
from check_plan_evidence import render
from cluster_plan_rules import cluster
from compare_vertex_transfer import inputs
from direct_gather_mode import finish
from draw_port_stream import checked
from fit_stitch_address_table import config
from plan_conditional_links import private
from predict_stitch_program import digest, read, record_json
from seam_fragments import signature

from experiments.structure import evaluate_walk as base
from experiments.structure import paired_walk
from experiments.structure import sewn_addresses as core

SPEC = Path("docs/sewn-address-transfer.md")
MODEL = "f6642dfcbf59d5add6d1e6300909c48ad254fcf845df3dc53f20bf6494d48ae4"
LISTS = "d6184ad606e85c2c842f5e8203205a55546603f14e606875b9bfb97954789da0"
LABELS = "9b70e739fe762936bac1491dfffa67d9826e3cd50511c191206d24021822ec58"
METRICS = ("order", "type", "role", "full")
SOURCES = ("supplied", "first", "diagnostic")


def prepare(paired, root):
    private(root)
    job = root / "shadow_choice"
    lists = job / "lists"
    prior, files = inputs(lists, "all", "propose_shadow_lists")
    if (
        len(files) != 2000
        or digest(lists / "all/done.json") != LISTS
        or prior["model"] != MODEL
        or digest(job / "model/done.json") != MODEL
    ):
        raise ValueError("Unrecognized planner")
    cfg = config(paired)
    geo = digest(paired / "geometry.train.jsonl")
    if (
        geo != read(paired / "paired.json")["train"]["geometry"]["sha256"]
        or read(job / "protocol.json")["paired"] != cfg["paired"]
    ):
        raise ValueError("Wrong inputs")
    stamp = {
        "code": digest(Path(__file__)),
        "spec": digest(SPEC),
        "lists": LISTS,
        "model": MODEL,
        "training": cfg,
        "geometry": geo,
        "modules": [digest(Path(m.__file__)) for m in (core, base, paired_walk)],
        "helpers": signature(
            (
                "audit_bundle_counts",
                "boundary_bundles",
                "fit_stitch_address_table",
                "audit_ordered_instructions",
                "audit_seam_menus",
                "audit_sewn_order",
                "score_rule_recovery",
                "stitch_topology",
                "cluster_plan_rules",
                "draw_port_stream",
                "direct_gather_mode",
                "probe_mate_length",
                "compare_visible_repairs",
            )
        ),
    }
    return lists, files, vocabulary(read(job / "model/done.json")), stamp


def predict(paired, lists, files, vocab, n):
    banks, total = core.fit(g for _, _, g in base.rows(paired, "program", 0, 8000))
    print("training", total, flush=True)
    for rank, key, obj in base.rows(paired, "geometry", 8000, 8000 + n):
        i = rank - 8000
        row = checked(lists, files, i)
        if row["train_rank"] != rank or len(row["candidates"]) != 4:
            raise ValueError("Missing proposal")
        graph = paired_walk.shell(obj)
        yield {
            "id": key,
            "rank": i,
            "train_rank": rank,
            "receipt": files[f"case_{i:03d}.json"],
            "supplied": core.decisions(graph, banks),
            "proposals": [
                core.decisions(core.restore(*vocab, c), banks)
                for c in row["candidates"]
            ],
        }


def grade(paired, root, folder, index, n):
    job = root / "shadow_choice/choice"
    prior, idx = inputs(job, "all", "learn_list_choice")
    if (
        prior["lists"] != LISTS
        or digest(job / "all/done.json") != LABELS
        or digest(job / "fit.json") != idx["fit.json"]
        or prior["paired"] != digest(paired / "paired.json")
    ):
        raise ValueError("Changed independent order check")
    archived = read(job / "fit.json")["labels"]
    for rank, key, g in base.rows(paired, "program", 8000, 8000 + n):
        i = rank - 8000
        r = checked(folder, index, i)
        supplied = r["supplied"]
        if (
            r["id"] != key
            or r["train_rank"] != rank
            or paired_walk.shell(g) != supplied["graph"]
        ):
            raise ValueError("Unpaired query")
        target = core.labels(g)
        group = sewn(core.structure(g), True)
        flags = [
            int(sewn(core.structure(v["graph"]), True) == group) for v in r["proposals"]
        ]
        if flags != archived[i - 1]:
            raise ValueError("Changed signed order")
        scores = {"supplied": core.scores(supplied, target)}
        pos = flags.index(1) + 1 if any(flags) else 0
        details = []
        null = dict.fromkeys(core.READERS, 0)
        if pos:
            v = r["proposals"][pos - 1]
            scores["diagnostic"] = core.scores(v, target)
            details = core.audit(v, supplied, target)
        else:
            scores["diagnostic"] = null
        scores["first"] = scores["diagnostic"] if pos == 1 else null
        if min(scores["supplied"].values()) < 1 or bool(pos) != (
            min(scores["diagnostic"].values()) > 0
        ):
            raise ValueError("Grading mismatch")
        yield {
            "rank": i,
            "group": base.fingerprint(group),
            "choice": pos,
            "scores": scores,
            "details": details,
        }


def tables(rows):
    if (
        len(rows) != 2000
        or sum(r["choice"] > 0 for r in rows) != 1345
        or sum(r["choice"] == 1 for r in rows) != 1178
    ):
        raise ValueError("Prior study drift")
    counts = []
    effects = []
    links = []
    for src in SOURCES:
        data = {}
        for m in core.READERS:
            y = np.array([r["scores"][src][m] for r in rows])
            data[m] = (y[:, None] > np.arange(4)).astype(int)
            counts.append(
                {
                    "source": src,
                    "method": m,
                    "n": len(rows),
                    **{k: int(x) for k, x in zip(METRICS, data[m].sum(0), strict=True)},
                }
            )
        delta = data["ordinal"] - data["named"]
        for key, col, b in zip(
            METRICS, delta.T, cluster([r["group"] for r in rows], delta), strict=True
        ):
            effects.append(
                {
                    "source": src,
                    "metric": key,
                    "gain": int((col > 0).sum()),
                    "loss": int((col < 0).sum()),
                    **{k: b[k] for k in ("groups", "delta_ppm", "lo_ppm", "hi_ppm")},
                }
            )
    for m in core.READERS:
        for tag in ("all", *core.DRIFT):
            stat = Counter()
            for r in rows:
                d = core.summarize_details(
                    [v for v in r["details"] if tag == "all" or v["drift"] == tag], m
                )
                stat.update(d)
                stat["damaged"] += int(d["broken"] > 0)
                stat["improved"] += int(d["repaired"] > 0)
                stat["represented"] += int(d["unique"] > 0)
            if stat["unique"] != sum(
                stat[k]
                for k in ("repaired", "broken", "retained_error", "retained_correct")
            ):
                raise ValueError("Local mismatch")
            links.append(
                {
                    "method": m,
                    "drift": tag,
                    **{
                        k: stat[k]
                        for k in (
                            "unique",
                            "ambiguous",
                            "ordinal_same",
                            "repaired",
                            "broken",
                            "retained_error",
                            "retained_correct",
                            "full_gain",
                            "full_loss",
                            "represented",
                            "damaged",
                            "improved",
                        )
                    },
                }
            )
    origin = links[0]
    diff = {(v["source"], v["metric"]): v["gain"] - v["loss"] for v in effects}
    gate = {
        "transfer": int(
            diff["first", "role"] >= 10
            and diff["first", "full"] >= 5
            and min(diff["diagnostic", k] for k in ("role", "full")) >= 0
        ),
        "train_generated": int(
            origin["damaged"] >= 64 and origin["broken"] > origin["repaired"]
        ),
    }
    return {
        "sewnslot_counts.csv": counts,
        "sewnslot_pairs.csv": effects,
        "sewnslot_drift.csv": links,
        "sewnslot_gate.csv": [gate],
    }


def run(paired, root, stage, first, published):
    if first and published:
        raise ValueError("No pilot export")
    lists, files, vocab, stamp = prepare(paired, root)
    study = root / "sewn_slots"
    out = study / stage
    out.mkdir(exist_ok=True, parents=True)
    n = 16 if first else 2000
    part = "first" if first else "all"
    if stage == "grade":
        pred = study / "predict"
        base.check(pred, "all")
        if read(pred / "protocol.json") != stamp:
            raise ValueError("Unknown predictions")
        index = read(pred / "all/done.json")["files"]
        if set(index) != {f"case_{j:03d}.json" for j in range(1, 2001)}:
            raise ValueError("Incomplete predictions")
        stamp = {**stamp, "input": digest(pred / "all/done.json"), "old": LABELS}
        stream = grade(paired, root, pred, index, n)
    else:
        stream = predict(paired, lists, files, vocab, n)
    if first:
        record_json(out / "protocol.json", stamp)
    else:
        if read(out / "protocol.json") != stamp:
            raise ValueError("Changed protocol")
        base.check(out, "first")
    if published:
        base.check(out, "all")
    source = digest(out / "protocol.json")
    saved = {}
    rows = []
    for j, r in enumerate(stream, 1):
        if r["rank"] != j:
            raise ValueError("Order drift")
        f = out / f"case_{j:03d}.json"
        rec = {**r, "source": source}
        if published or (not first and j <= 16):
            if read(f) != rec:
                raise ValueError("Reproduction failed")
        else:
            record_json(f, rec)
        saved[f.name] = digest(f)
        if stage == "grade":
            rows.append(r)
        if j % 500 == 0:
            print(stage, j, flush=True)
    if len(saved) != n:
        raise ValueError("Incomplete run")
    summary = tables(rows) if stage == "grade" and not first else {}
    if published:
        expected = read(out / "all/done.json")["files"]
        if any(expected[k] != v for k, v in saved.items()):
            raise ValueError("Changed row")
    else:
        finish(out, part, saved, summary)
    for k, v in summary.items():
        path = out / part / k
        if (
            render(v) != path.read_bytes()
            or published
            and path.read_bytes() != Path("reports", k).read_bytes()
        ):
            raise ValueError("Summary changed")
        print(k, digest(path))
    print(stage, digest(out / part / "done.json"), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("paired", type=Path)
    p.add_argument("root", type=Path)
    p.add_argument("stage", choices=("predict", "grade"))
    p.add_argument("--first", action="store_true")
    p.add_argument("--published", action="store_true")
    run(**vars(p.parse_args()))
