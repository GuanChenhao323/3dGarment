"""Evaluate count guidance only after sealing all proposed plans."""

import argparse
import json
from pathlib import Path

from check_drawn_requests import compatible, topology
from compare_vertex_transfer import inputs
from contact_guided_search import pick
from direct_gather_mode import finish
from draw_count_reserve import choices
from draw_port_stream import checked
from measure_external_fronts import key
from predict_stitch_program import digest, read, record_json
from score_anonymous_beam import shape
from score_coupled_images import cohort
from seam_fragments import signature
from stitch_topology import contour_key, structure
from train_contact_counts import FIELDS, counts

MODES = ("original", "seams", "shift", "guided")
BINARY = (
    "drawn",
    "count",
    "graph",
    "unsigned",
    "signed",
    "beam_count",
    "beam_graph",
    "beam_signed",
    "all_counts",
)


def compare(target, b, j):
    truth = counts(target[1])
    reference = topology(target[1])
    signed = contour_key(*target)
    unsigned = key(target)
    rows = []
    for cand in b:
        g = shape(cand["actions"])
        z = counts(g[1])
        same = int(z == truth)
        link = int(compatible(topology(g[1]), reference))
        hit = int(contour_key(*g) == signed)
        loose = int(key(g) == unsigned)
        if not hit <= loose <= link <= same:
            raise ValueError("Inconsistent incidence")
        rows.append(
            {
                "count": int(z[0] == truth[0]),
                "all_counts": same,
                "graph": link,
                "signed": hit,
                "unsigned": loose,
                "totals": z,
            }
        )
    if (j is None) != (not b):
        raise ValueError("Empty beam")
    chosen = (
        rows[j]
        if rows
        else dict.fromkeys(("count", "all_counts", "graph", "signed", "unsigned"), 0)
    )
    return dict(
        drawn=int(bool(b)),
        **chosen,
        **{
            "beam_" + k: max((v[k] for v in rows), default=0)
            for k in ("count", "graph", "signed")
        },
    )


def measure(d, g, p, ref):
    target = structure(json.loads(ref["geometry_text"]))
    candidates = {"original": d["beam"], **p["controls"], "guided": p["beam"]}
    metrics = {}
    for arm, b in candidates.items():
        j = choices(b)["mean"] if arm == "original" else pick(b)
        metrics[arm] = compare(target, b, j)
        if arm == "original" and (
            d["pick"] != j
            or any(g[k] != metrics[arm][k] for k in ("signed", "unsigned"))
        ):
            raise ValueError("Baseline mismatch")
        if arm == "guided" and p["pick"] != j:
            raise ValueError("Wrong selected plan")
    if set(metrics) != set(MODES):
        raise ValueError("Missing control")

    def selected(x):
        return None if x["pick"] is None else x["beam"][x["pick"]]["actions"]

    if p["changed"] != int(selected(p) != selected(d)):
        raise ValueError("Unexpected plan change")
    return {
        "metrics": metrics,
        "p": p["p"],
        "shift": p["shift"],
        "target": counts(target[1]),
        "support": g["support"],
        "changed": p["changed"],
    }


def tables(rows):
    results = []
    heads = []
    pairs = []
    for tag in ("all", "seen", "unseen", "changed"):
        group = [
            r
            for r in rows
            if tag in ("all", r["support"]) or (tag == "changed" and r["changed"])
        ]
        if not group:
            continue
        n = len(group)
        for m in MODES:
            results.append(
                dict(
                    support=tag,
                    method=m,
                    n=n,
                    **{k: sum(r["metrics"][m][k] for r in group) for k in BINARY},
                )
            )
            if m == "guided":
                continue
            for k in BINARY:
                diffs = [r["metrics"]["guided"][k] - r["metrics"][m][k] for r in group]
                pairs.append(
                    {
                        "support": tag,
                        "control": m,
                        "metric": k,
                        "n": n,
                        "gain": diffs.count(1),
                        "loss": diffs.count(-1),
                    }
                )
        for m in ("p", "shift"):
            for i, k in enumerate(FIELDS):
                e = [abs(r[m][i] - r["target"][i]) for r in group]
                heads.append(
                    {
                        "support": tag,
                        "method": m,
                        "metric": k,
                        "n": n,
                        "exact": e.count(0),
                        "absolute": sum(e),
                    }
                )
    return {"scores.csv": results, "pairs.csv": pairs, "strata.csv": heads}


def sources(paired, refs, draw, grade, proposal, out):
    roots = (draw, grade, proposal)
    meta, files = zip(
        *(
            inputs(root, "all", s)
            for root, s in zip(
                roots,
                ("draw_role_amount", "grade_role_amount", "draw_contact_counts"),
                strict=True,
            )
        ),
        strict=True,
    )
    hashes = [digest(x / "all/done.json") for x in roots]
    if not (
        out.resolve().is_relative_to(Path.home().resolve())
        and meta[0]["paired"] == digest(paired / "paired.json")
        and meta[1]["refs"] == digest(refs)
        and meta[1]["source"] == meta[2]["baseline"] == hashes[0]
    ):
        raise ValueError("Different predictions")
    return roots, files, hashes, cohort(paired, refs)


def joined(i, roots, files, cases):
    name = f"case_{i:03d}.json"
    ref = cases[i - 1]
    d, g, p = [checked(root, f, i) for root, f in zip(roots, files, strict=True)]
    if (
        not g["input"] == p["baseline"] == files[0][name]
        or g["design"] != ref["design_id"]
    ):
        raise ValueError("Unpaired case")
    return d, g, p, ref


def run(paired, refs, draw, grade, proposal, out, first):
    roots, files, hashes, cases = sources(paired, refs, draw, grade, proposal, out)
    out.mkdir(exist_ok=True, parents=True)
    record_json(
        out / "protocol.json",
        {
            "code": digest(Path(__file__)),
            "sources": hashes,
            "helpers": signature(
                (
                    "check_drawn_requests",
                    "score_coupled_images",
                    "stitch_topology",
                    "measure_external_fronts",
                    "contact_guided_search",
                    "train_contact_counts",
                    "score_anonymous_beam",
                    "beam_prefix",
                )
            ),
        },
    )
    stamp = digest(out / "protocol.json")
    pilot = None if first else read(out / "first/done.json")
    output = {}
    rows = []
    for i in range(113, 121 if first else 501):
        name = f"case_{i:03d}.json"
        if pilot and i <= 120:
            row = checked(out, pilot["files"], i)
        else:
            row = dict(rank=i, source=stamp, **measure(*joined(i, roots, files, cases)))
            record_json(out / name, row)
        rows.append(row)
        output[name] = digest(out / name)
    finish(out, "first" if first else "all", output, tables(rows))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    for k in ("paired", "refs", "draw", "grade", "proposal", "out"):
        ap.add_argument(k, type=Path)
    ap.add_argument("--first", action="store_true")
    run(**vars(ap.parse_args()))
