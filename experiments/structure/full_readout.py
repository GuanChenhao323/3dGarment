"""Bound command recovery over the full local vocabulary with the reference available."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from audit_ordered_instructions import annotated
from check_plan_evidence import render
from cluster_plan_rules import cluster
from direct_gather_mode import finish
from draw_port_stream import checked
from plan_conditional_links import PILOT, private
from predict_stitch_program import digest, read, record_json
from score_coupled_images import cohort

from experiments.structure import grade_bank_readout as earlier
from experiments.structure import grade_split_assembly as prior
from experiments.structure import slot_ceiling as ceiling
from sewable.gen.stitch_program import compact

src, test, base, cap = earlier.src, earlier.test, earlier.base, earlier.cap
STUDY = src.model.STUDY + "/full_readout"
SPEC = Path("docs/full-readout.md")
PRED = "1369c402ea39257f27ae8a4dabd9350a5ae70fe7b5c7e24dc21ba6796480de8b"
OLD = "1020c7fa74ff327f1ec95f9af2e37c151472d5b872737657d80c4310132d1285"
SHAPE = "9862f4e5dfd677592d860a5434bcda812c305a4f69a97331d2ce634457b8f2b2"
PAIRS = {"shape": "exact", "direction": "direction", "fixed": "amount"}


def protocol(features, paired, refs):
    return {
        "code": digest(Path(__file__)),
        "spec": digest(SPEC),
        "inputs": [PRED, OLD, SHAPE],
        "protocols": [
            m.protocol(features, paired, refs) for m in (prior, earlier, ceiling)
        ],
    }


def available(lists, restricted, full):
    aligned = [z for m, z in lists.items() if not m.startswith("shift")]
    hits = {k: max(z[col] for z in aligned) for k, col in PAIRS.items()}
    if any(full[k] == 0 and restricted[k] == 1 for k in test.LEVEL):
        raise ValueError("Restricted exceeds full")
    if any(
        full[k] == 0 and any(z[col] for z in lists.values()) for k, col in PAIRS.items()
    ):
        raise ValueError("Missing generated witness")
    return hits


def rows(features, root, paired, refs, ids):
    ar = src.beam.src.archive
    pred = ar(root, prior.STUDY, prior.protocol(features, paired, refs), PRED)
    old = ar(root, earlier.STUDY, earlier.protocol(features, paired, refs), OLD)
    layout = ar(root, ceiling.STUDY, ceiling.protocol(features, paired, refs), SHAPE)
    fixed = ar(root, src.STUDY, src.protocol(features, paired), earlier.PRED)
    raw, bank = src.model.train(paired, 10000)
    check, values = test.catalog(paired)
    if check != bank or len(bank) != 408:
        raise ValueError("Reader drift")
    lookup = cap.index(raw, False)
    truth = cohort(paired, refs)
    for i in ids:
        f = f"case_{i:03d}.json"
        archives = pred, old, layout, fixed
        a, b, c, d = [checked(*v, i) for v in archives]
        if (
            a["input"][3] != fixed[1][f]
            or b["input"][0] != fixed[1][f]
            or any(a[k] != b[k] or b[k] != c[k] for k in ("group", "novel", "unseen"))
        ):
            raise ValueError("Archive mismatch")
        choices = src.unpack(d["entries"], bank)
        r = truth[i - 1]
        gold = annotated(
            cap.old.structure(json.loads(r["geometry_text"])),
            truth=cap.old.expected(*cap.old.reference(r)),
        )
        full, proofs = test.audit(gold, lookup, choices, values)
        if full["shape"] != c["scores"]["full"]["supported"]:
            raise ValueError("Changed structural ceiling")
        restricted = {k: b["scores"]["union"][k] for k in test.LEVEL}
        hits = available(a["scores"], restricted, full)
        yield {
            "rank": i,
            "input": [v[1][f] for v in archives],
            "scores": full,
            "restricted": restricted,
            "lists": hits,
            "proofs": proofs,
            **{k: a[k] for k in ("group", "novel", "unseen")},
        }


def decision(z):
    if z["unknown"] or not z["shape"]:
        return "unknown"
    if 2 * z["fixed"] >= z["shape"]:
        return "ranking"
    if 2 * z["both"] < z["shape"]:
        return "support"
    if z["shape"] - z["direction"] > z["direction"] - z["fixed"]:
        return "roles"
    return "values"


def tables(result):
    out = []
    attribution = []
    pairs = []
    for tag, n in earlier.prior.prev.g.TAGS.items():
        part = [r for r in result if tag == "all" or r[tag]]
        if len(part) != n:
            raise ValueError("Wrong denominator")
        head = {"subset": tag, "n": n}
        v = [r["scores"] for r in part]
        row = {
            **head,
            **{k: sum(x[k] == 1 for x in v) for k in test.LEVEL},
            "unknown": sum(any(j < 0 for j in x.values()) for x in v),
        }
        row["decision"] = decision(row)
        out.append(row)
        attribution.append(
            {
                **head,
                **{
                    k: sum(earlier.categories(x) == k for x in v)
                    for k in (
                        "no_shape",
                        "reachable",
                        "amount_only",
                        "role_only",
                        "either",
                        "joint",
                        "outside",
                        "unresolved",
                    )
                },
            }
        )
        tests = [
            (m, k)
            for m in ("lists", "restricted")
            for k in (PAIRS if m == "lists" else test.LEVEL)
        ]
        complete = [
            r for r in part if all(min(r["scores"][k], r[m][k]) >= 0 for m, k in tests)
        ]
        if not complete:
            raise ValueError("No complete cases")
        delta = np.array(
            [[r["scores"][k] - r[m][k] for m, k in tests] for r in complete]
        )
        ci = cluster([r["group"] for r in complete], delta)
        for (m, k), d, t in zip(tests, delta.T, ci, strict=True):
            pairs.append(
                {
                    **head,
                    "resolved": len(complete),
                    "control": m,
                    "metric": k,
                    "full": sum(r["scores"][k] for r in complete),
                    "previous": sum(r[m][k] for r in complete),
                    "gain": int(sum(d > 0)),
                    "loss": int(sum(d < 0)),
                    **t,
                }
            )
    return {
        "full_readout.csv": out,
        "full_readout_pairs.csv": pairs,
        "full_readout_attribution.csv": attribution,
    }


def run(features, root, paired, refs, first, published):
    private(root)
    torch.set_num_threads(1)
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
