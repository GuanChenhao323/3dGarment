"""Evaluate name-free component votes on identical independent-generator maps."""

import argparse
import json
from collections import Counter
from pathlib import Path

from check_plan_evidence import render
from compare_vertex_transfer import inputs
from draw_port_stream import checked
from exchange_generated_instructions import join
from fit_rooted_reader import LEVELS, PLAN
from paired8_transfer import load_sources, private, reference
from paired_endpoint import DEVELOPMENT, locked
from paired_fallback_capacity import AUDIT
from paired_program_peers import archive
from predict_stitch_program import digest
from project_agreed_values import get
from project_stitch_addresses import ARMS
from score_rule_recovery import KINDS, expected, score
from seam_fragments import signature

PRED = "ea82919f7495e339231a17e0c1109399f3fc785285b2d0fbdd599fb6c75c7882"
FIELDS = ("target", "pred", "match", "kind", "side", "three")
MODES = ("words", "root", "named")


def evaluate(pred, item, proof, grade, text, labels):
    rejected = pred is None
    if rejected != bool(grade["generation_rejected"]):
        raise ValueError("Different rejection")
    stitches = [] if rejected else json.loads(text)["stitches"]
    links = [] if rejected else proof["initial"]
    levels = Counter()
    if not rejected:
        for l, tie, link in zip(
            pred["root"]["levels"], pred["tied"], links, strict=True
        ):
            if tie and l != "default":
                raise ValueError("Tied endpoints were directed")
            k = "tie" if tie else l
            levels[k + "_matched" if link["gt"] else k + "_missing"] += 1
    data = {"levels": dict(levels), "rejected": int(rejected)}
    for m in MODES:
        ops = (
            []
            if rejected
            else (
                get(item, "procedure")["operations"] if m == "named" else pred[m]["ops"]
            )
        )
        if len(ops) != len(stitches):
            raise ValueError("Missing instruction")
        v = score(labels, stitches, ops, links)
        z = v["all"]
        if (
            z["match"] != grade["matched"]
            or z["complete"] != grade["complete"]
            or z["pred"] != grade["n_pred"]
        ):
            raise ValueError("Changed correspondence")
        if m == "named" and (z["kind"], z["side"], z["three"], z["full_rule"]) != tuple(
            grade[k] for k in ("kind", "side", "correct", "full_rule")
        ):
            raise ValueError("Lookup drift")
        data[m] = {
            k: {
                f: r[f]
                for f in (FIELDS + ("full_rule", "full_side") if k == "all" else FIELDS)
            }
            for k, r in v.items()
        }
    return data


def gate(totals):
    idx = {
        (r["arm"], r["mode"]): r
        for r in totals
        if r["cohort"] == "all" and r["kind_group"] == "all"
    }
    return all(idx[k, "root"]["side"] > idx[k, "words"]["side"] for k in ARMS) and any(
        idx[k, "root"][m] > idx[k, "named"][m]
        for k in ARMS
        for m in ("full_rule", "three")
    )


def tables(rows):
    if len(rows) != 500 or sum(r["unseen"] for r in rows) != 111:
        raise ValueError("Unexpected target set")
    totals = []
    backoff = []
    for cohort in ("all", "unseen"):
        for arm in ARMS:
            g = [r[arm] for r in rows if cohort == "all" or r["unseen"]]
            meta = {
                "cohort": cohort,
                "arm": arm,
                "n": len(g),
                "rejected": sum(x["rejected"] for x in g),
            }
            for m in MODES:
                for key in ("all", *KINDS):
                    values = [r[m][key] for r in g]
                    totals.append(
                        {
                            **meta,
                            "mode": m,
                            "kind_group": key,
                            **{f: sum(x[f] for x in values) for f in FIELDS},
                            **{
                                f: sum(x[f] for x in values) if key == "all" else ""
                                for f in ("full_rule", "full_side")
                            },
                        }
                    )
            for k in (*LEVELS, "tie"):
                backoff.append(
                    {
                        **meta,
                        "level": k,
                        **{
                            f: sum(v["levels"].get(k + "_" + f, 0) for v in g)
                            for f in ("matched", "missing")
                        },
                    }
                )
    return {
        "rooted_scores.csv": totals,
        "rooted_levels.csv": backoff,
        "rooted_gate.csv": [{"advance": int(gate(totals))}],
    }


def run(val, adr, refs, root, first, published):
    private(root)
    pred = root / "rooted_predictions"
    out = root / "rooted_grade"
    audit = val.parent / "continued_dev_9468483f/audit"
    hashes, source, _, _, texts, truth = load_sources(val, adr, refs)
    meta, labels = join(audit)
    if (
        digest(pred / "all/done.json") != PRED
        or digest(audit / "all.json") != AUDIT
        or meta["scores"] != locked(val / "graded.json", DEVELOPMENT)["scores"]
    ):
        raise ValueError("Unsealed predictions")
    _, pi = inputs(pred, "all", "predict_rooted_reader")
    stamp = {
        "code": digest(Path(__file__)),
        "code_name": Path(__file__).name,
        "plan": digest(PLAN),
        "inputs": hashes,
        "refs": digest(refs),
        "archive": PRED,
        "audit": AUDIT,
        "helpers": signature(
            (
                "paired8_transfer",
                "paired_program_peers",
                "project_agreed_values",
                "score_rule_recovery",
                "score_stitch_program",
                "fit_rooted_reader",
                "predict_rooted_reader",
            )
        ),
    }
    protocol = digest(audit / "protocol.json")

    def one(i, name):
        d, g, sig = source(i)
        rec = checked(pred, pi, i)
        label = locked(audit / name, labels[name])
        if (
            label["rank"] != i
            or label["protocol"] != protocol
            or rec["input"] != sig["draw8"]
        ):
            raise ValueError("Order drift")
        truth_labels = expected(*reference(truth[i - 1]))
        return {
            "input": [pi[name], sig, labels[name]],
            "unseen": label["unseen"],
            **{
                arm: evaluate(
                    rec["readers"][arm],
                    d["drawings"][arm],
                    g["proof"][arm],
                    g["results"][arm + "_procedure"],
                    texts[arm][i - 1],
                    truth_labels,
                )
                for arm in ARMS
            },
        }

    if published:
        old, index = inputs(out, "all", Path(__file__).stem)
        if stamp != old:
            raise ValueError("Protocol drift")
        rows = [checked(out, index, i) for i in range(1, 501)]
        for k, table in tables(rows).items():
            if any(
                p.read_bytes() != render(table)
                for p in (out / "all" / k, Path("reports", k))
            ):
                raise ValueError("Public table drift")
    else:
        archive(out, stamp, first, one, tables)
    path = out / ("first" if first else "all")
    for p in sorted(path.glob("*.csv")):
        print(p.name, digest(p))
    print(digest(path / "done.json"))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("val", "adr", "refs", "root"):
        p.add_argument(k, type=Path)
    g = p.add_mutually_exclusive_group()
    for opt in ("first", "published"):
        g.add_argument("--" + opt, action="store_true")
    run(**vars(p.parse_args()))
