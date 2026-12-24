"""Check flips and cyclic order on the paired 8B evaluator's actual transfers."""

import argparse
from pathlib import Path

import numpy as np
import paired8_transfer as base
from predict_stitch_program import digest, read, record_json
from seam_fragments import signature
from summarize_visual_mates import interval

from experiments.structure import draw_novel_counts as model
from experiments.structure import sewn_mapping as geom
from sewable.eval import metrics
from sewable.gen.stitch_program import compact

SPEC = Path("docs/paired8-direction.md")
STUDY = "paired8_direction"
JOINT = (0, 34, 63, 0, 32, 58, 64)
COMPARE = ("geometry_raw", "geometry_procedure", "program_equal", "program_procedure")
FIELDS = (
    "rejected",
    "complete",
    "entry_panel",
    "entry_cycle",
    "entry_flip",
    "entry_signed",
    "alternative",
    "verified",
    "signed_verified",
    "joint",
    "signed_joint",
    "matched",
    "wrong_flip",
    "f1_ppm",
    "flip_f1_ppm",
)


def flags(a, b, panels, mapping):
    src, succ, mate = a
    dst, nxt, peer = b
    if not (
        len(mate) == len(peer) == len(mapping) > 0
        and set(mate) == set(mapping)
        and set(peer) == set(mapping.values())
        and all(
            mapping[mate[u][0]] == peer[v][0] and panels[u[0]] == v[0]
            for u, v in mapping.items()
        )
    ):
        raise ValueError("Not a complete stitch match")
    panel = int(
        set(panels) == set(src)
        and len(panels) == len(dst)
        and set(panels.values()) == set(dst)
    )
    cycle = int(all(mapping[succ[u]] == nxt[v] for u, v in mapping.items()))
    flip = int(all(mate[u][1] == peer[v][1] for u, v in mapping.items()))
    signed = int(geom.signed(a, b, panels, mapping))
    if panel * cycle * flip != signed:
        raise ValueError("Direction disagreement")
    return {"panel": panel, "cycle": cycle, "flip": flip, "signed": signed}


def address(p, gt, links):
    key = {frozenset((tuple(s.a), tuple(s.b))): s.flip for s in gt.stitches}
    if len(key) != len(gt.stitches):
        raise ValueError("Ambiguous reference pair")
    mapping = {}
    wrong = []
    seen = set()
    for j, (s, r) in enumerate(zip(p.stitches, links, strict=True)):
        if r["stitch"] != j:
            raise ValueError("Stitch order drift")
        if r["gt"] is None:
            continue
        left, right = map(tuple, r["gt"])
        pair = frozenset((left, right))
        if pair in seen or pair not in key:
            raise ValueError("Duplicate or missing reference")
        seen.add(pair)
        if s.flip != key[pair]:
            wrong.append(j)
        for u, v in ((tuple(s.a), left), (tuple(s.b), right)):
            if mapping.setdefault(u, v) != v:
                raise ValueError("Inconsistent endpoint")
    return mapping, wrong, len(seen)


def full(p, gt, graph, links):
    _, info = base.intent_transfer(p, gt, graph)
    if compact(info["per_stitch"]) != compact(links):
        raise ValueError("Changed geometric transfer")
    mapping, wrong, n = address(p, gt, links)
    if not len(p.stitches) == len(gt.stitches) == n > 0:
        raise ValueError("Partial map")
    panels = {x: y for x, y, _ in metrics.match_panels(p, gt)["pairs"]}
    a, b = geom.system(p), geom.system(gt)
    status = flags(a, b, panels, mapping)
    exists = int(geom.signature(a) == geom.signature(b))
    if status["signed"] > exists or status["flip"] != int(not wrong):
        raise ValueError("Inconsistent signed result")
    return {
        **status,
        "exists": exists,
        "wrong": wrong,
        "panels": panels,
        "links": sorted(mapping.items()),
    }


def ppm(tp, m, n):
    if not m or not n or not tp:
        return 0
    p = tp / m
    r = tp / n
    return round(1e6 * 2 * p * r / (p + r))


def case(i, draw, grade, raw, example, texts, ref):
    ready = base.survivors(i, draw, grade, raw, example, texts, ref)
    gt, graph = base.reference(ref)
    evidence = {}
    scores = {}
    for arm in ("geometry", "program"):
        orig = raw[i, arm]
        complete = int(orig["complete"])
        proof = grade["proof"][arm]
        variants = [k for k in base.ARMS if k.startswith(arm + "_")]
        if not proof:
            if (
                complete
                or any(k in ready for k in variants)
                or not grade["results"][arm + "_equal"]["generation_rejected"]
            ):
                raise ValueError("Lost generation")
            for k in variants:
                scores[k] = {**dict.fromkeys(FIELDS, 0), "rejected": 1}
            continue
        p = base.parse_output(texts[arm][i - 1], arm)[0]
        initial = proof["initial"]
        before = full(p, gt, graph, initial) if complete else {}
        evidence[arm] = {"before": before, "after": {}}
        for k in variants:
            policy = k.split("_")[1]
            verified = int(k in ready)
            joint = 0
            if policy == "raw":
                links = initial
                expected = round(float(orig["f1"]) * 1e6)
            else:
                rec = grade["results"][k]
                if rec["complete"] != complete or verified != rec["verified"]:
                    raise ValueError("Changed verification")
                joint = rec["joint"]
                expected = rec["f1_ppm"]
                post = proof["post"]
                owner = post[policy].get("owner", policy)
                links = post[owner]["correspondence"]
            _, wrong, n = address(p, gt, links)
            m, t = len(p.stitches), len(gt.stitches)
            f = ppm(n, m, t)
            if f != expected:
                raise ValueError(f"Different F1 {i} {k} {f} {expected}")
            signed = 0
            if verified:
                q, _, _, j = ready[k]
                if j != joint or not complete:
                    raise ValueError("Parent changed")
                after = before if policy == "raw" else full(q, gt, graph, links)
                if (
                    before["links"] != after["links"]
                    or before["signed"] != after["signed"]
                ):
                    raise ValueError("Unstable verified map")
                evidence[arm]["after"][policy] = after
                signed = before["signed"] * after["signed"]
            scores[k] = {
                "rejected": 0,
                "complete": complete,
                **{
                    "entry_" + f: before.get(f, 0)
                    for f in ("panel", "cycle", "flip", "signed")
                },
                "alternative": before.get("exists", 0) - before.get("signed", 0),
                "verified": verified,
                "signed_verified": signed,
                "joint": joint,
                "signed_joint": signed * joint,
                "matched": n,
                "wrong_flip": len(wrong),
                "f1_ppm": f,
                "flip_f1_ppm": ppm(n - len(wrong), m, t),
            }
    return {"evidence": evidence, "scores": scores}


def tables(rows):
    if [r["rank"] for r in rows] != list(range(1, 501)):
        raise ValueError("Wrong population")
    scores = []
    pairs = []
    for k, v, j in zip(base.ARMS, base.PARENTS, JOINT, strict=True):
        seq = [r["scores"][k] for r in rows]
        s = {f: sum(r[f] for r in seq) for f in FIELDS}
        if (
            s["verified"] != v
            or s["joint"] != j
            or s["complete"] != (141 if k.startswith("geometry") else 126)
        ):
            raise ValueError("Published totals disagree")
        for f in ("flip_f1_ppm", "f1_ppm"):
            s[f] = round(s[f] / 500)
        s["lost_cycle"] = sum(r["verified"] * (1 - r["entry_cycle"]) for r in seq)
        s["lost_flip"] = sum(r["verified"] * (1 - r["entry_flip"]) for r in seq)
        s["lost_panel"] = sum(r["verified"] * (1 - r["entry_panel"]) for r in seq)
        scores.append({"method": k, "n": 500, **s})
    for k in COMPARE:
        names = ["verified", "signed_verified", "f1_ppm", "flip_f1_ppm"]
        if k != "geometry_raw":
            names += ["joint", "signed_joint"]
        d = np.array(
            [
                [r["scores"]["program_emitted"][f] - r["scores"][k][f] for f in names]
                for r in rows
            ],
            float,
        )
        d[:, 2:4] /= 1e6
        for f, col, (m, lo, hi) in zip(names, d.T, interval(d), strict=True):
            pairs.append(
                {
                    "control": k,
                    "metric": f,
                    "n": 500,
                    "gain": int(sum(col > 0)),
                    "loss": int(sum(col < 0)),
                    "diff_ppm": int(m),
                    "lo": int(lo),
                    "hi": int(hi),
                }
            )
    return {"paired8_direction.csv": scores, "paired8_direction_pairs.csv": pairs}


def run(val, adr, refs, root, published):
    base.private(root)
    hashes, get, raw, cases, texts, truth = base.load_sources(val, adr, refs)
    out = root / STUDY
    stamp = {
        "code": digest(Path(__file__)),
        "spec": digest(SPEC),
        "sources": hashes,
        "validation": base.DEVELOPMENT,
        "refs": digest(refs),
        "helpers": signature(
            (
                "paired8_transfer",
                "grade_stitch_addresses",
                "score_stitch_program",
                "paired_endpoint",
                "summarize_visual_mates",
                "stitch_topology",
                "cross_generator_coverage",
                "project_stitch_addresses",
            )
        ),
        "modules": [digest(Path(m.__file__)) for m in (geom, metrics, model)],
        "transfer": digest(Path("sewable/eval/sewability.py")),
    }
    if not published:
        out.mkdir(exist_ok=True)
        record_json(out / "protocol.json", stamp)
    if read(out / "protocol.json") != stamp:
        raise ValueError("Changed protocol")
    for part, n in (("first", 8), ("all", 500)):
        rows = []
        for i in range(1, n + 1):
            draw, grade, sig = get(i)
            rows.append(
                {
                    "rank": i,
                    "input": sig,
                    **case(i, draw, grade, raw, cases[i - 1], texts, truth[i - 1]),
                }
            )
            if i % 50 == 0:
                print(i, flush=True)
        model.save(out, part, rows, published, tables(rows) if n == 500 else None)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ("val", "adr", "refs", "root"):
        cli.add_argument(name, type=Path)
    cli.add_argument("--published", action="store_true")
    run(**vars(cli.parse_args()))
