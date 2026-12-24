"""Replay fixed-address scoring on partial projections after all choices are sealed."""

import argparse
from pathlib import Path

import grade_stitch_addresses as grade
import numpy as np
from predict_stitch_program import digest, read, record_json
from summarize_visual_mates import interval

from experiments.structure import partial_projection as src
from experiments.structure import retention_seams as old

base = src.base
SPEC = src.SPEC
STUDY = "grade_partial_projection"
FIELDS = (
    "t2",
    "verified",
    "joint",
    "cut",
    "own",
    "repair",
    "harm",
    "net",
    "iou_ppm",
    "f1_ppm",
)
CONTROLS = ("projected", "own")


def compact(x):
    return {
        k: x[k] for k in ("t2", "verified", "joint", "cut", "own", "iou_ppm", "f1_ppm")
    }


def measures(x, r, h):
    return {**compact(x), "repair": r, "harm": h, "net": r - h}


def fixed(text, arm, drawing, target, p, z, ref, links):
    # assess memoizes geometry by coordinates. Only read the requested method.
    pos = {k: y.vertices.tolist() for k, y in z.panels.items()}
    motion = base.displacement(p, z)
    variants = {
        k: {**v, "vertices": pos, "motion": motion} if "owner" not in v else v
        for k, v in drawing["variants"].items()
    }
    rows, proof = grade.assess(text, arm, {**drawing, "variants": variants}, target)
    x = rows[src.ARMS[arm]]
    if base.compact(proof["initial"]) != base.compact(links) or any(
        x[k] != ref[k]
        for k in ("matched", "complete", "full_rule", "n_pred", "n_gt", "correct")
    ):
        raise ValueError("Reference or instructions changed")
    y = measures({**x, "cut": x["t1_fail"]}, x["repair"], x["harm"])
    return y, proof["post"]


def assess(arm, pred, prev, seams, draw, history, text, ref, i):
    x = pred["arms"][arm]
    y = prev[arm]
    s = seams[arm]
    t = history["results"][arm + "_" + src.ARMS[arm]]
    if x is None:
        if y or not (s["rejected"] and t["generation_rejected"]):
            raise ValueError("Different rejection")
        return None
    if (
        y is None
        or s["rejected"]
        or x["after"] != x["n"] - t["own_bad"]
        or (x["before"] == x["n"]) != y["raw"]["own"]
        or t["matched"] != s["matched"]
        or (x["after"] < x["n"]) != y["use_raw"]["own"]
    ):
        raise ValueError("Parent disagreement")
    raw = measures(y["raw"], 0, 0)
    projected = measures(y["projected"], s["repair"], s["harm"])
    own = "raw" if y["use_raw"]["own"] else "projected"
    scores = {"projected": projected, "own": raw if own == "raw" else projected}
    control = {"raw": raw, "projected": projected}
    details = {
        "projected": {
            "choice": "projected",
            "veto": "",
            "kept": x["moved"],
            "travel": x["travel"],
        },
        "own": {
            "choice": own,
            "veto": "",
            "kept": x["moved"] if own == "projected" else 0,
            "travel": x["travel"] if own == "projected" else 0,
        },
    }
    proof = {}
    memo = {}
    if i <= 8 or any(x[m]["choice"] == "mixed" for m in src.MODES):
        item = draw["drawings"][arm]
        p = base.parse_output(text, arm)[0]
        q, ops = base.reconstruct(p, item["variants"], src.ARMS[arm])
        target = base.reference(ref)
        links = history["proof"][arm]["initial"]
        if i <= 8 and fixed(text, arm, item, target, p, q, t, links)[0] != projected:
            raise ValueError("Cannot replay projection")
    for m in src.MODES:
        u = x[m]
        details[m] = {k: u[k] for k in ("choice", "veto", "kept", "travel")}
        if u["choice"] == "mixed":
            key = tuple(tuple(r) for r in u["selected"])
            if key not in memo:
                z = src.restore(p, q, set(key))
                if (
                    len(key) != u["kept"]
                    or src.veto(z, p)
                    or np.flatnonzero(src.errors(z, ops) > 3).tolist() != u["bad"]
                ):
                    raise ValueError("Unreproducible selection")
                memo[key], proof[m] = fixed(text, arm, item, target, p, z, t, links)
            scores[m] = memo[key]
        else:
            scores[m] = control[u["choice"]]
        if scores[m]["own"] != int(not u["bad"]):
            raise ValueError("Different self compliance")
    return {
        "matched": s["matched"],
        "complete": s["complete"],
        "scores": scores,
        "details": details,
        "proof": proof,
    }


def decide(a, b, c, d):
    return int(
        a["net"] >= 148
        and a["f1_total"] - b["f1_total"] >= 3000 * 500
        and a["cut"] < b["cut"]
        and a["iou_total"] - b["iou_total"] >= -1000 * 500
        and all(a[k] >= b[k] for k in ("t2", "verified", "joint", "own"))
        and c["net"] > 61
        and all(c[k] >= d[k] for k in ("f1_total", "verified", "joint"))
    )


def tables(rows):
    if [r["rank"] for r in rows] != list(range(1, 501)):
        raise ValueError("Wrong denominator")
    out = []
    comparisons = []
    index = {}
    for arm in src.ARMS:
        sub = [r[arm] for r in rows]
        ok = [x for x in sub if x]
        v = {}
        for m in (*CONTROLS, *src.MODES):
            coords = [x["details"][m] for x in ok]
            z = np.array(
                [[x["scores"][m][k] if x else 0 for k in FIELDS] for x in sub], int
            )
            v[m] = z
            s = {
                "arm": arm,
                "policy": m,
                "n": 500,
                "rejected": 500 - len(ok),
                **{
                    q: sum(x["choice"] == q for x in coords)
                    for q in ("mixed", "raw", "projected")
                },
                "veto": sum(bool(x["veto"]) for x in coords),
                "kept": sum(x["kept"] for x in coords),
                "travel_mm": round(sum(x["travel"] for x in coords)),
                "matched": sum(x["matched"] for x in ok),
                **{
                    k: round(w.mean()) if k.endswith("_ppm") else int(w.sum())
                    for k, w in zip(FIELDS, z.T, strict=True)
                },
            }
            out.append(s)
            index[arm, m] = {
                **s,
                "iou_total": int(z[:, -2].sum()),
                "f1_total": int(z[:, -1].sum()),
            }
            if m in CONTROLS:
                continue
            for ref in CONTROLS:
                diff = (z - v[ref]).astype(float)
                diff[:, -2:] /= 1e6
                for k, w, (avg, lo, hi) in zip(
                    FIELDS, diff.T, interval(diff), strict=True
                ):
                    comparisons.append(
                        {
                            "arm": arm,
                            "policy": m,
                            "base": ref,
                            "metric": k,
                            "n": 500,
                            "up": int((w > 0).sum()),
                            "down": int((w < 0).sum()),
                            "diff_ppm": int(avg),
                            "lo": int(lo),
                            "hi": int(hi),
                        }
                    )
    gate = [
        {
            "policy": m,
            "pass": decide(
                *(
                    index[k, j]
                    for k in ("program", "geometry")
                    for j in (m, "projected")
                )
            ),
        }
        for m in src.MODES
    ]
    return {
        "partial_scores.csv": out,
        "partial_pairs.csv": comparisons,
        "partial_gate.csv": gate,
    }


def run(val, adr, refs, root, published):
    base.private(root)
    studies = {
        src.STUDY: digest(root / src.STUDY / "all/done.json"),
        old.prior.STUDY: "4353f74f24671cb3aec34feab5292c141d4036065bafe60692e333968762d732",
        old.STUDY: "ea2564942bc7ec16ae7a5accaed439a45abda7857ff05e7809aa77cf41ea4d00",
    }
    arc = [
        (root / k, old.prior.cross.prev.bind(root / k, h)) for k, h in studies.items()
    ]
    tag = read(root / src.STUDY / "protocol.json")
    if tag["spec"] != digest(SPEC) or tag["code"] != digest(Path(src.__file__)):
        raise ValueError("Changed blind decisions")
    hashes, get, _, cases, texts, truth = base.load_sources(val, adr, refs)
    if tag["draw"] != hashes["draw8"] or tag["validation"] != base.DEVELOPMENT:
        raise ValueError("Different inputs")
    stamp = {
        "code": digest(Path(__file__)),
        "spec": digest(SPEC),
        "archives": studies,
        "refs": digest(refs),
        "sources": hashes,
        "helpers": base.signature(
            (
                "paired8_transfer",
                "summarize_visual_mates",
                "grade_stitch_addresses",
                "score_stitch_program",
                "rematch_coupled_images",
                "score_rule_recovery",
                "solve_local_seam_graph",
            )
        ),
        "transfer": digest(Path("sewable/eval/sewability.py")),
        "metrics": digest(Path("sewable/eval/metrics.py")),
    }
    out = root / STUDY
    if not published:
        out.mkdir(exist_ok=True)
        record_json(out / "protocol.json", stamp)
    if read(out / "protocol.json") != stamp:
        raise ValueError("Different study")
    for part, n in (("first", 8), ("all", 500)):
        rows = []
        for i in range(1, n + 1):
            key = f"case_{i:03d}.json"
            sig = [idx[key] for _, idx in arc]
            pred, prev, seams = [base.archive(p, idx, i) for p, idx in arc]
            draw, history, original = get(i)
            ref = truth[i - 1]
            if not (
                seams["input"][0] == sig[1]
                and seams["input"][1] == prev["input"][0]
                and pred["input"] == original["draw8"]
                and all(
                    cases[i - 1][k] == ref[k]
                    for k in ("design_id", "garment_id", "images")
                )
            ):
                raise ValueError("Unpaired predictions")
            rows.append(
                {
                    "rank": i,
                    "input": sig,
                    **{
                        k: assess(
                            k, pred, prev, seams, draw, history, texts[k][i - 1], ref, i
                        )
                        for k in src.ARMS
                    },
                }
            )
            if i % 25 == 0:
                print(i, flush=True)
        src.writer.save(out, part, rows, published, tables(rows) if n == 500 else None)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ("val", "adr", "refs", "root"):
        cli.add_argument(name, type=Path)
    cli.add_argument("--published", action="store_true")
    run(**vars(cli.parse_args()))
