"""Score the sealed generated-only panel retention decisions against fixed 8B grades."""

import argparse
from pathlib import Path

import numpy as np
from predict_stitch_program import digest, read, record_json
from summarize_visual_mates import interval

from experiments.structure import blind_panel_retention as src
from experiments.structure import paired8_panel_switch as cross

SPEC = src.SPEC
STUDY = "grade_panel_retention"
CROSS = "1c4b6f5877295a38357628df98196c47fb725781b4db943899bad1ae21dece56"
base = src.base
ORDER = ("projected", "raw", *src.MODES)
FIELDS = ("t2", "verified", "joint", "cut", "own", "iou_ppm", "f1_ppm", "flip_f1_ppm")


def audit(row, history, direction, grade, raw, i, arm):
    k = arm + "_" + src.ARMS[arm]
    orig = raw[i, arm]
    r = grade["results"][k]
    hit = row["arms"][arm]
    prior = history["arms"][arm]
    a, b = direction["scores"][arm + "_raw"], direction["scores"][k]
    if hit is None:
        if prior or not (r["generation_rejected"] and a["rejected"] and b["rejected"]):
            raise ValueError("Missing prediction")
        return None
    if (
        not prior
        or hit["post_ok"] != r["own"]
        or b["verified"] != r["verified"]
        or b["joint"] != r["joint"]
    ):
        raise ValueError("Outcome changed")
    decision = src.decide(np.asarray(hit["cost"]), hit["post_ok"])
    if any(hit[l] != v for l, v in decision.items()):
        raise ValueError("Choice drift")
    if prior["t2"] != r["t2"] - int(orig["t2"]) or prior["verified"] != r["verified"]:
        raise ValueError("Different study")
    old = {
        "t2": int(orig["t2"]),
        "verified": a["verified"],
        "joint": a["verified"] * r["full_rule"] * hit["raw_ok"],
        "cut": int(orig["t1_fail"]),
        "own": hit["raw_ok"],
        "iou_ppm": round(1e6 * float(orig["iou"])),
        "f1_ppm": a["f1_ppm"],
        "flip_f1_ppm": a["flip_f1_ppm"],
    }
    new = {
        "cut": r["t1_fail"],
        "flip_f1_ppm": b["flip_f1_ppm"],
        **{m: r[m] for m in FIELDS if m not in ("cut", "flip_f1_ppm")},
    }
    if new["f1_ppm"] != b["f1_ppm"] or old["f1_ppm"] != round(1e6 * float(orig["f1"])):
        raise ValueError("Wrong F1")
    return {
        "changed": prior["changed"],
        "projected": new,
        "raw": old,
        "use_raw": {m: hit[m] for m in src.MODES},
    }


def vector(r, mode):
    if r is None:
        return np.zeros(len(FIELDS), int)
    q = (
        mode
        if mode in ("raw", "projected")
        else ("raw" if r["use_raw"][mode] else "projected")
    )
    return np.array([r[q][k] for k in FIELDS], int)


def decide(index, m):
    a = index["program", m]
    b = index["program", "projected"]
    c = index["program", "own"]
    return int(
        a["gain_ppm"] >= 3000
        and a["lo"] > 0
        and all(a[k] >= b[k] for k in ("t2", "verified", "joint", "own"))
        and a["cut"] <= b["cut"]
        and index["geometry", m]["gain_ppm"] >= 0
        and (a["gain_ppm"] > c["gain_ppm"] or a["verified"] > c["verified"])
    )


def tables(rows):
    if [r["rank"] for r in rows] != list(range(1, 501)):
        raise ValueError("Wrong population")
    out = []
    comparisons = []
    index = {}
    for arm in src.ARMS:
        sub = [r[arm] for r in rows]
        changed = np.array([bool(r and r["changed"]) for r in sub])
        ok = np.array([bool(r) for r in sub])
        raw, post = [
            np.stack([vector(r, k) for r in sub]) for k in ("raw", "projected")
        ]
        loss = changed & (post[:, 6] < raw[:, 6])
        if (ok.sum(), changed.sum(), loss.sum()) != (
            (474, 129, 60) if arm == "geometry" else (468, 133, 67)
        ):
            raise ValueError("Historical maps disagree")
        for m in ORDER:
            choose = (
                ok
                if m == "raw"
                else np.zeros(len(ok), bool)
                if m == "projected"
                else np.array([bool(r and r["use_raw"][m]) for r in sub])
            )
            z = np.stack([vector(r, m) for r in sub])
            np.testing.assert_array_equal(z, np.where(choose[:, None], raw, post))
            diff = (z - post).astype(float)
            diff[:, 5:] /= 1e6
            stats = interval(diff)
            means = {
                k: int(col.sum()) if j < 5 else round(col.mean())
                for j, (k, col) in enumerate(zip(FIELDS, z.T, strict=True))
            }
            s = {
                "arm": arm,
                "policy": m,
                "n": 500,
                "rejected": int((~ok).sum()),
                "restored": int(choose.sum()),
                "changed": int(changed.sum()),
                "avoided": int((changed & choose).sum()),
                "missed": int((changed & ~choose).sum()),
                "losses": int(loss.sum()),
                "rescued": int((loss & choose).sum()),
                "gain_ppm": int(stats[6, 0]),
                "lo": int(stats[6, 1]),
                "hi": int(stats[6, 2]),
                **means,
            }
            index[arm, m] = s
            out.append(s)
            if m == "projected":
                continue
            for name, col, (mid, lo, hi) in zip(FIELDS, diff.T, stats, strict=True):
                comparisons.append(
                    {
                        "arm": arm,
                        "policy": m,
                        "metric": name,
                        "n": 500,
                        "up": int((col > 0).sum()),
                        "down": int((col < 0).sum()),
                        "diff_ppm": int(mid),
                        "lo": int(lo),
                        "hi": int(hi),
                    }
                )
    gate = [{"policy": m, "pass": decide(index, m)} for m in src.MODES[:2]]
    return {
        "retention_scores.csv": out,
        "retention_pairs.csv": comparisons,
        "retention_gate.csv": gate,
    }


def run(val, adr, refs, root, published):
    base.private(root)
    studies = {
        src.STUDY: digest(root / src.STUDY / "all/done.json"),
        cross.STUDY: CROSS,
        cross.prev.STUDY: cross.PARENT,
        cross.prev.prev.STUDY: cross.prev.PARENT,
    }
    arc = [(root / k, cross.prev.bind(root / k, h)) for k, h in studies.items()]
    tag = read(root / src.STUDY / "protocol.json")
    if tag["spec"] != digest(SPEC) or tag["code"] != digest(Path(src.__file__)):
        raise ValueError("Wrong predictions")
    hashes, get, raw, cases, _, truth = base.load_sources(val, adr, refs)
    if tag["draw"] != hashes["draw8"] or tag["validation"] != base.DEVELOPMENT:
        raise ValueError("Different inputs")
    stamp = {
        "code": digest(Path(__file__)),
        "spec": digest(SPEC),
        "archives": studies,
        "refs": digest(refs),
        "sources": hashes,
        "helpers": base.signature(
            ("paired8_transfer", "summarize_visual_mates", "grade_stitch_addresses")
        ),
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
            pred, hist, loss, direct = [base.archive(p, idx, i) for p, idx in arc]
            _, grade, original = get(i)
            if not (
                hist["input"] == sig[2]
                and loss["input"] == sig[3]
                and direct["input"] == original
                and pred["input"] == original["draw8"]
                and cases[i - 1]["design_id"] == truth[i - 1]["design_id"]
            ):
                raise ValueError("Unpaired predictions")
            rows.append(
                {
                    "rank": i,
                    "input": sig,
                    **{
                        k: audit(pred, hist, direct, grade, raw, i, k) for k in src.ARMS
                    },
                }
            )
        src.writer.save(out, part, rows, published, tables(rows) if n == 500 else None)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ("val", "adr", "refs", "root"):
        cli.add_argument(name, type=Path)
    cli.add_argument("--published", action="store_true")
    run(**vars(cli.parse_args()))
