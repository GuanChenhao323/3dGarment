"""Audit changes in directed commands separately from downstream cutting and rematching."""

import argparse
from pathlib import Path

from check_plan_evidence import render
from compare_vertex_transfer import inputs
from compare_visible_repairs import pair
from draw_permission_vote import READERS, SPEC
from draw_port_stream import checked
from grade_neutral_joint import EXTRA, FIELDS
from grade_permission_vote import SOURCES
from grade_typed_links import SUPPORT
from marginal_draw import seal
from plan_conditional_links import PILOT, private
from predict_stitch_program import digest
from repeat_typed_grade import ALL
from score_coupled_images import cohort
from score_rule_recovery import agreement, expected
from score_stitch_program import reference
from seam_fragments import signature

from sewable.gen.stitch_program import expand

PRIOR = "44c58b940d886d0f9d4ef59997f6bca002fe9e6fa4556d77726c7e9926f0ed43"
ARMS = ("original", *READERS)
METRICS = ("kind", "side", "three")
PAIRED = ("full_rule", "verified", "joint", "t1_fail", "exact_joint")


def hits(obj, codes, truth, trace):
    out = []
    for i, (s, op, link) in enumerate(
        zip(obj["stitches"], expand(obj, codes), trace, strict=True)
    ):
        if i != link["stitch"]:
            raise ValueError("Wrong order")
        row = {}
        if link["gt"] is not None:
            ga, gb = link["gt"]
            k, donor, v, y = truth[pair(ga, gb)]
            if k != "seam_equal":
                row = agreement(k, v, y, op, tuple(s[int(tuple(ga) != donor)]))
        out.append({k: row.get(k, 0) for k in METRICS})
    return out


def changes(a, b, groups):
    totals = {}
    covered = [i for group in groups for i in group]
    if len(covered) != len(set(covered)) or any(
        x != y and i not in covered for i, (x, y) in enumerate(zip(a, b, strict=True))
    ):
        raise ValueError("Unexplained switch")
    for k in METRICS:
        delta = [y[k] - x[k] for x, y in zip(a, b, strict=True)]
        bygroup = [sum(delta[i] for i in ix) for ix in groups]
        totals.update(
            {
                k: sum(y[k] for y in b),
                k + "_gain": delta.count(1),
                k + "_loss": delta.count(-1),
                k + "_better": sum(d > 0 for d in bygroup),
                k + "_worse": sum(d < 0 for d in bygroup),
                k + "_positive": sum(max(0, d) for d in bygroup),
                k + "_negative": sum(max(0, -d) for d in bygroup),
            }
        )
    return dict(switched=len(groups), changed=int(bool(groups)), **totals)


def compare(d, old, row, check, s, truth):
    records = d["entries"] + row["fresh"]
    idx = {"original": d["runs"][s]["original"], **row["runs"][s]}
    u = records[idx["original"]]["draft"]
    obj = d["drawings"][u].get("geometry")
    if obj is None and any(
        not z["generation_rejected"] for z in check["scores"][s].values()
    ):
        raise ValueError("Lost rejection")
    votes = row["evidence"][s]
    groups = {
        "original": [],
        "always": [v["indices"] for v in votes],
        "length": [v["indices"] for v in votes if v["take"]],
        "complement": [v["indices"] for v in votes if not v["take"]],
    }
    scores = check["scores"][s]
    if scores["original"] != old["scores"][s]["original"]:
        raise ValueError("Changed baseline")
    base = scores["original"]
    out = {}
    for k in ARMS:
        e = records[idx[k]]
        if e["draft"] != u:
            raise ValueError("Different drawing")
        result = (
            hits(obj, e["rules"], truth, old["proofs"][u]["initial"]["correspondence"])
            if obj is not None
            else []
        )
        if k == "original":
            baseline = result
        stats = changes(baseline, result, groups[k])
        z = scores[k]
        if stats["three"] != z["ease_hits"] + z["gather_hits"]:
            raise ValueError("Different grading")
        effects = {}
        for field in PAIRED:
            effects[field + "_gain"] = int(z[field] > base[field])
            effects[field + "_loss"] = int(z[field] < base[field])
        out[k] = dict(**z, **stats, **effects)
    for key in (
        "switched",
        *(
            k + "_" + f
            for k in METRICS
            for f in ("gain", "loss", "positive", "negative")
        ),
    ):
        if out["always"][key] != out["length"][key] + out["complement"][key]:
            raise ValueError("Wrong switch partition")
    return out


def tables(rows, first):
    scores = []
    effects = []
    for tag, n in SUPPORT.items():
        g = [r for r in rows if tag == "all" or r[tag]]
        if not first and len(g) != n:
            raise ValueError("Changed cohort")
        if not g:
            continue
        for s in ALL:
            for k in ARMS:
                z = [r["runs"][s][k] for r in g]
                info = {
                    "support": tag,
                    "seed": s,
                    "arm": k,
                    "n": len(g),
                    "target": sum(r["target"] for r in g),
                }
                counts = {f: sum(r[f] for r in z) for f in z[0] if f != "peak_um"}
                scores.append(
                    dict(
                        **info,
                        **{
                            f: counts[f]
                            for f in (*FIELDS, *EXTRA, *METRICS, "switched", "changed")
                            if f != "peak_um"
                        },
                        peak_um=max(r["peak_um"] for r in z),
                    )
                )
                effects.append(
                    dict(
                        **info,
                        **{
                            f: c
                            for f, c in counts.items()
                            if f.endswith(
                                (
                                    "_gain",
                                    "_loss",
                                    "_positive",
                                    "_negative",
                                    "_better",
                                    "_worse",
                                )
                            )
                        },
                    )
                )
    return {"permit_scores.csv": scores, "permit_changes.csv": effects}


def run(root, paired, refs, first, published):
    private(root)
    names = {**SOURCES, "permission_verification": "grade_permission_vote"}
    src = {k: inputs(root / k, "all", v) for k, v in names.items()}
    hashes = {k: digest(root / k / "all/done.json") for k in src}
    meta = src["permission_verification"][0]
    if not (
        hashes["permission_drawings"] == PRIOR
        and meta["paired"] == digest(paired / "paired.json")
        and meta["refs"] == digest(refs)
        and meta["spec"] == digest(SPEC)
        and all(meta["inputs"][k] == hashes[k] for k in SOURCES)
    ):
        raise ValueError("Wrong cohort")
    stamp = {
        "code_name": Path(__file__).name,
        "code": digest(Path(__file__)),
        "helpers": signature(
            (
                *names.values(),
                "score_rule_recovery",
                "score_coupled_images",
                "score_stitch_program",
                "marginal_draw",
            )
        ),
        "plan": digest(SPEC),
        "inputs": hashes,
        "paired": meta["paired"],
        "refs": meta["refs"],
    }
    truth = cohort(paired, refs)
    rows = []
    for i in PILOT if first else range(1, 501):
        name = f"case_{i:03d}.json"
        ids = {k: f[name] for k, (_, f) in src.items()}
        d, o, row, check = [
            checked(root / k, src[k][1], i)
            for k in (
                "forest_patterns",
                "forest_verification",
                "permission_drawings",
                "permission_verification",
            )
        ]
        if any(check["input"][k] != ids[k] for k in SOURCES):
            raise ValueError("Changed inputs")
        target = expected(*reference(truth[i - 1]))
        runs = {s: compare(d, o, row, check, s, target) for s in ALL}
        rows.append(
            {
                "rank": i,
                "input": ids,
                "runs": runs,
                "unseen": check["unseen"],
                "novel": check["novel"],
                "target": sum(v[0] != "seam_equal" for v in target.values()),
            }
        )
    out = root / "permission_summary"
    data = tables(rows, first)
    if not published:
        seal(out, stamp, rows, first, data)
    part = "first" if first else "all"
    m, files = inputs(out, part, Path(__file__).stem)
    if stamp != m or any(
        checked(out, files, r["rank"]) != {**r, "source": digest(out / "protocol.json")}
        for r in rows
    ):
        raise ValueError("Different evaluation")
    for k, t in data.items():
        path = out / part / k
        if (
            path.read_bytes() != render(t)
            or published
            and path.read_bytes() != Path("reports", k).read_bytes()
        ):
            raise ValueError("Changed aggregate")
        print(k, digest(path))
    print(digest(out / part / "done.json"))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "paired", "refs"):
        p.add_argument(k, type=Path)
    mode = p.add_mutually_exclusive_group()
    mode.add_argument("--first", action="store_true")
    mode.add_argument("--published", action="store_true")
    run(**vars(p.parse_args()))
