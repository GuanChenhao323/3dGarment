"""Validate image-only slot generation and test if the reference quotas fit the optional slots."""

import argparse
import json
from pathlib import Path

from compare_vertex_transfer import inputs
from decode_aligned_quotas import collapse
from direct_gather_mode import finish
from draw_port_stream import checked
from grade_parallel_quotas import MODES, evaluate
from partition_planned_support import GROUPS
from predict_stitch_program import digest, read, record_json
from score_coupled_images import cohort
from seam_fragments import signature
from stitch_topology import structure
from train_planned_stitches import ARMS

STAGES = ("serial", "balanced", "ordinal_raw", "ordinal", "aligned_raw", "aligned")


def fits(vocab, p):
    """Greedy subsequence test is exact because every slot admits skip."""
    j = 0
    for s in vocab:
        if j < len(p) and p[j] in s[1:]:
            j += 1
    return int(j == len(p))


def tables(rows):
    scores = []
    for tag in ("all", "unseen", *GROUPS):
        g = [r for r in rows if tag in r["tags"]]
        if not g:
            continue
        for stage in STAGES:
            for a in ARMS:
                for m in MODES:

                    def count(k, s=stage, a=a, m=m, g=g):
                        return [r["results"][s][a][m][k] for r in g]

                    v = {k: sum(count(k)) for k in g[0]["results"][stage][a][m]}
                    for k in ("both", "degrees", "incidence", "exact"):
                        for ref in ("serial", "balanced", "ordinal"):
                            diff = [
                                x - y
                                for x, y in zip(count(k), count(k, ref), strict=True)
                            ]
                            v[f"{k}_{ref}_gain"] = diff.count(1)
                            v[f"{k}_{ref}_loss"] = diff.count(-1)
                    for k in g[0]["capacity"]:
                        v[k] = sum(r["capacity"][k] for r in g)
                    scores.append(
                        dict(support=tag, stage=stage, arm=a, method=m, n=len(g), **v)
                    )
    return {"scores.csv": scores}


def run(paired, refs, fit, decoded, prior, reveal, baseline, out, first):
    part = "first" if first else "all"
    dm, df = inputs(decoded, part, "decode_aligned_quotas")
    pm, pf = inputs(prior, "all", "reassign_planned_edges")
    _, rf = inputs(reveal, "all", "reveal_panel_budgets")
    bm, bf = inputs(baseline, "all", "grade_quota_transitions")
    if not (
        out.resolve().is_relative_to(Path.home().resolve())
        and pm["refs"] == bm["refs"] == digest(refs)
        and pm["reveal"] == digest(reveal / "all/done.json")
        and dm["paired"] == digest(paired / "paired.json")
        and dm["fit"] == digest(fit / "all/done.json")
        and bm["sources"][:2] == [digest(q / "all/done.json") for q in (prior, reveal)]
    ):
        raise ValueError("Split drift")
    vocab = {k: v["vocab"] for k, v in read(fit / "all/done.json")["models"].items()}
    out.mkdir(parents=True, exist_ok=True)
    record_json(
        out / "protocol.json",
        {
            "code": digest(Path(__file__)),
            "helpers": signature(
                (
                    "decode_aligned_quotas",
                    "grade_parallel_quotas",
                    "balance_panel_quotas",
                    "score_prefix_beam",
                    "score_anonymous_beam",
                    "beam_contour_capacity",
                    "draw_port_stream",
                    "stitch_topology",
                    "score_coupled_images",
                    "partition_planned_support",
                )
            ),
            "refs": digest(refs),
            "decoded": digest(decoded / "protocol.json"),
            "sources": [digest(q / "all/done.json") for q in (prior, reveal, baseline)],
        },
    )
    stamp = digest(out / "protocol.json")
    pilot = None if first else inputs(out, "first", "grade_aligned_quotas")[1]
    files = {}
    rows = []
    for i, ref in enumerate(cohort(paired, refs)[112 : 120 if first else 500], 113):
        name = f"case_{i:03d}.json"
        d = checked(decoded, df, i)
        p = checked(prior, pf, i)
        q = checked(reveal, rf, i)
        base = checked(baseline, bf, i)
        if not (
            p["tags"] == q["tags"] == base["tags"] and set(d["plans"]) == set(STAGES)
        ):
            raise ValueError("Unpaired plans")
        result = evaluate(structure(json.loads(ref["geometry_text"])), d, p)
        audit = {}
        for k, w in vocab.items():
            audit[k + "_support"] = fits(w, q["quota"])
            for s in (k, k + "_raw"):
                rec = d["plans"][s]
                if collapse(w, rec["slots"]) != rec["plan"]:
                    raise ValueError("Changed slot path")
                audit[s + "_plan"] = int(rec["plan"] == q["quota"])
        for k in STAGES[:2]:
            if result[k] != base["results"][k]:
                raise ValueError("Changed baseline")
        r = {
            "rank": i,
            "source": stamp,
            "input": df[name],
            "tags": p["tags"],
            "capacity": audit,
            "results": result,
        }
        if pilot and i <= 120 and checked(out, pilot, i) != r:
            raise ValueError("Changed pilot")
        record_json(out / name, r)
        files[name] = digest(out / name)
        rows.append(r)
    if len(rows) != (8 if first else 388):
        raise ValueError("Missing cases")
    finish(out, part, files, tables(rows))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    for k in ("paired", "refs", "fit", "decoded", "prior", "reveal", "baseline", "out"):
        ap.add_argument(k, type=Path)
    ap.add_argument("--first", action="store_true")
    run(**vars(ap.parse_args()))
