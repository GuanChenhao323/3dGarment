"""Complete the T2 and fidelity audit of the local ablation, then pair with sealed partner grades."""

import argparse
import json
from pathlib import Path

import numpy as np
from grade_joint_runs import assess_new
from grade_stitch_vertex import RULES, sealed
from predict_stitch_program import digest, read, record_json
from run_free_boundary import KEYS
from score_coupled_images import cohort
from score_joint_runs import effect
from seam_fragments import signature
from solve_shared_lengths import groups
from summarize_visual_mates import interval, write

from sewable.gen.stitch_program import compact

EXTRA = (
    "t2",
    "strict",
    "iou_ppm",
    "f1_ppm",
    "cd_um",
    "post_complete",
    "lost",
    "reassigned",
    "verified",
    "exact_verified",
)


def check(z, old):
    for k in RULES:
        if not z[k]["valid"] or any(z[k][s] != old[k][s] for s in KEYS):
            raise ValueError("Changed eligibility or verification")


def summarize(rows, paired):
    totals = []
    tests = []
    for tag, g in groups(rows):
        for k in RULES:
            for m in ("local", "paired") if paired else ("local",):
                stats = {z: sum(r[m][k][z] for r in g) for z in EXTRA}
                for z in ("iou_ppm", "f1_ppm", "cd_um"):
                    stats[z] = round(stats[z] / len(g))
                totals.append(
                    {"support": tag, "n": len(g), "drawing": m, "rule": k, **stats}
                )
            if paired:
                delta = np.array(
                    [
                        [
                            (r["paired"][k][z] - r["local"][k][z])
                            / (1e6 if z.endswith("_ppm") else 1)
                            for z in EXTRA
                        ]
                        for r in g
                    ]
                )
                for key, values, ci in zip(
                    EXTRA, delta.T, interval(delta), strict=True
                ):
                    tests.append(
                        {"rule": k, **effect(tag, "paired", "local", key, values, ci)}
                    )
    return totals, tests


def run(paired, refs, pred, raw, local, out, first, partner):
    if not out.resolve().is_relative_to(Path.home().resolve()):
        raise ValueError("Home only")
    part = "first" if first else "all"
    n = 8 if first else 500
    cfg = read(local / "score/protocol.json")
    if (
        cfg["code"] != digest(Path(__file__).with_name("compare_local_vertex.py"))
        or cfg["helpers"] != signature(cfg["helpers"])
        or cfg["pred"] != digest(pred / "protocol.json")
        or read(raw / "protocol.json")["refs"] != digest(refs)
        or read(pred / "protocol.json")["paired"] != digest(paired / "paired.json")
    ):
        raise ValueError("Changed local study")
    dp = sealed(pred, part)
    dl = sealed(local / "score", part)
    ds = sealed(local / "solve", part)
    dr = sealed(raw, part)
    if partner:
        proof = read(partner / "protocol.json")
        if (
            not proof["full"]
            or proof["raw"] != digest(raw / "protocol.json")
            or proof["code"]
            != digest(Path(__file__).with_name("grade_stitch_vertex.py"))
            or proof["helpers"] != signature(proof["helpers"])
            or cfg["gate"] != digest(partner.parent / "gate/protocol.json")
        ):
            raise ValueError("Different paired results")
        dg = sealed(partner, part)
        prior = sealed(out / "full", part)
        gate = sealed(partner.parent / "gate", part)
    root = out / ("contrast" if partner else "full")
    root.mkdir(exist_ok=True, parents=True)
    record_json(
        root / "protocol.json",
        {
            "code": digest(Path(__file__)),
            "control": digest(local / "score/protocol.json"),
            "partner": digest(partner / "protocol.json") if partner else None,
            "helpers": signature(
                (
                    "grade_joint_runs",
                    "grade_stitch_vertex",
                    "rematch_coupled_images",
                    "run_free_boundary",
                    "score_joint_runs",
                    "summarize_visual_mates",
                )
            ),
        },
    )
    source = digest(root / "protocol.json")
    rows = []
    files = {}
    for i, c in enumerate(cohort(paired, refs)[:n], 1):
        name = f"case_{i:03d}.json"
        if (
            dl[name] != digest(local / "score" / name)
            or dp[name] != digest(pred / name)
            or ds[name] != digest(local / "solve" / name)
            or dr[name] != digest(raw / name)
        ):
            raise ValueError("Changed local case")
        v = read(local / "score" / name)
        if v["rank"] != i or v["prediction"] != dp[name] or v["solution"] != ds[name]:
            raise ValueError("Changed local order")
        origin = {
            "source": source,
            "rank": i,
            "control": dl[name],
            "unseen": v["unseen"],
        }
        if partner:
            if (
                prior[name] != digest(out / "full" / name)
                or dg[name] != digest(partner / name)
                or v["gate"] != gate[name]
            ):
                raise ValueError("Changed partner")
            origin.update(local_source=prior[name], partner_source=dg[name])
        path = root / name
        if not path.exists():
            if partner:
                a = read(out / "full" / name)
                b = read(partner / name)
                if (
                    a["control"] != dl[name]
                    or b["raw"] != dr[name]
                    or b["rank"] != i
                    or a["rank"] != i
                    or b["unseen"] != v["unseen"]
                ):
                    raise ValueError("Different cohorts")
                z = {"local": a["local"], "paired": b["paired"]}
            else:
                d = read(pred / name)
                sol = read(local / "solve" / name)
                z0 = assess_new(
                    c, d["local"], sol["paths"], v["local"]["equal"]["exact"], True, v
                )
                z = {"local": z0["results"], "proof": z0["proof"]}
            record_json(path, json.loads(compact({**origin, **z})))
        r = read(path)
        if any(r[k] != value for k, value in origin.items()):
            raise ValueError("Stale record")
        for m in ("local", "paired") if partner else ("local",):
            check(r[m], v[m])
        rows.append(r)
        files[name] = digest(path)
        if i % 25 == 0:
            print(root.name, i, flush=True)
    folder = root / part
    folder.mkdir(exist_ok=True)
    totals, tests = summarize(rows, bool(partner))
    for k, items in (("summary", totals), ("paired", tests)):
        if items:
            dest = folder / (k + ".csv")
            write(dest, items)
            files[part + "/" + dest.name] = digest(dest)
    record_json(folder / "done.json", {"source": source, "files": files})
    print("complete", root.name, n, len(totals), len(tests), flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    for k in ("paired", "refs", "pred", "raw", "local", "out"):
        ap.add_argument(k, type=Path)
    ap.add_argument("--first", action="store_true")
    ap.add_argument("--partner", type=Path)
    run(**vars(ap.parse_args()))
