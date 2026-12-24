"""Separate loss of continuous sewing progress from flips at the tolerance."""

import argparse
from pathlib import Path

import numpy as np
import score_rule_recovery as rule
from predict_stitch_program import digest, read, record_json
from summarize_visual_mates import interval

from experiments.structure import grade_partial_projection as prev
from experiments.structure import paired8_direction as signed
from sewable.check import t2_seams as checks
from sewable.check.seamline import seam_line_residual

STUDY = "partial_residuals"
SPEC = Path("docs/partial-residuals.md")
BLIND = "5b319379792ad0e2822a31f184f7730f7316b91abf19d2d8aefbb5af346c83ce"
base = prev.base
src = prev.src
GROUPS = ("correct", "type", "donor", "amount")
POLICIES = ("raw", "projected", "own", *src.MODES, "equal")
CONFIG = checks.CheckConfig()


def category(op, ref):
    kind, a, _, r, length = ref
    hits = rule.agreement(kind, r, length, op, a)
    if not hits.get("kind"):
        return "type"
    if not hits.get("side"):
        return "donor"
    return "correct" if hits["three"] else "amount"


def recover(p, gt, labels, links):
    _, _, n = signed.address(p, gt, links)
    found = {}
    for stitch, l in zip(p.stitches, links, strict=True):
        if l["gt"] is None:
            if l["source"] != "unmatched":
                raise ValueError("Fallback drift")
            continue
        ga, gb = l["gt"]
        kind, long, r, length = labels[rule.pair(ga, gb)]
        if (
            l["source"] != "gt_match"
            or kind != l["type"]
            or long not in (tuple(ga), tuple(gb))
        ):
            raise ValueError("Wrong declaration")
        a, b = stitch.a, stitch.b
        if tuple(ga) != long:
            a, b = b, a
        found[rule.pair(a, b)] = (kind, tuple(a), tuple(b), r, length)
    if len(found) != n:
        raise ValueError("Match count changed")
    return found


def measure(kind, a, b, r, la, lb):
    rec = {
        "type": kind,
        "a": a,
        "b": b,
        "stitch": 0,
        "constraint": None,
        "source": "gt_match",
        "intent_missing": False,
        "params": {"r": r, "r_max": r},
    }
    report = checks.Report("one")
    fun = {
        "seam_equal": checks._seam_equal,
        "ease": checks._ease,
        "gather": checks._gather,
    }
    fun[kind](report, rec, la, lb, CONFIG)
    d = float(seam_line_residual(kind, la, lb, r))
    if not np.isfinite(d):
        raise ValueError("Non-finite measurement")
    return d, report.items[-1].status in ("pass", "warn")


def evaluate(z, refs):
    return {
        k: measure(t, a, b, r, z.edge(a).length(), z.edge(b).length())
        for k, (t, a, b, r, _) in refs.items()
    }


def changes(before, after):
    x, old = before
    y, new = after
    saved = max(x - 3, 0) - max(y - 3, 0)
    return {
        "matched": 1,
        "repair": int(new and not old),
        "harm": int(old and not new),
        "start": int(x > 3),
        "end": int(y > 3),
        "fixed": int(y <= 3 < x),
        "broken": int(x <= 3 < y),
        "net": int(x > 3) - int(y > 3),
        "saved": saved,
        "persistent": saved if min(x, y) > 3 else 0.0,
    }


FIELDS = tuple(changes((0, False), (0, False)))


def group(refs, ops, start, end):
    groups = {g: dict.fromkeys(FIELDS, 0) for g in GROUPS}
    pred = {rule.pair(*o[1:3]): o for o in ops}
    if len(pred) != len(ops):
        raise ValueError("Duplicate instruction")
    for key, v in refs.items():
        g = groups[category(pred[key], v)]
        for k, x in changes(start[key], end[key]).items():
            g[k] += x
    return groups


def totals(seq):
    return {k: sum(x[k] for x in seq) for k in FIELDS}


def methods(arm):
    return (*POLICIES, "procedure") if arm == "program" else POLICIES


def case(arm, text, item, grade, target, labels, pick, partial):
    if pick is None:
        if partial or "invalid" not in item:
            raise ValueError("Unexpected rejection")
        return None
    p = base.parse_output(text, arm)[0]
    gt = target[0]
    refs = recover(p, gt, labels, grade["proof"][arm]["initial"])
    start = evaluate(p, refs)
    source = src.ARMS[arm]
    q, ops = base.reconstruct(p, item["variants"], source)
    z = {"raw": p, "projected": q}
    cache = {}
    out = {}
    for m in methods(arm):
        key = m if m in ("equal", "procedure") else source
        original = grade["results"][arm + "_" + key]
        if m in ("equal", "procedure"):
            shape, cmd = base.reconstruct(p, item["variants"], m)
        elif m == "raw":
            shape, cmd = p, ops
        else:
            choice = partial["details"][m]["choice"]
            if choice == "mixed":
                shape = src.restore(p, q, {tuple(k) for k in pick[m]["selected"]})
            else:
                shape = z[choice]
            cmd = ops
        coords = base.compact({k: y.vertices.tolist() for k, y in shape.panels.items()})
        if coords not in cache:
            cache[coords] = evaluate(shape, refs)
        out[m] = group(refs, cmd, start, cache[coords])
        v = totals(list(out[m].values()))
        expected = partial["scores"].get(m, original)
        if not (
            v["matched"] == original["matched"] == partial["matched"]
            and out[m]["correct"]["matched"] == original["correct"]
            and (
                m == "raw"
                or (v["repair"] == expected["repair"] and v["harm"] == expected["harm"])
            )
            and (
                m not in ("projected", "equal", "procedure")
                or v["end"] == original["over"]
            )
        ):
            raise ValueError(f"Changed score {arm} {m}")
    return {
        "missing": len(labels) - len(refs),
        "unmatched": len(p.stitches) - len(refs),
        "matched": len(refs),
        "scores": out,
    }


def aggregate(rows, arm, m):
    sub = [r[arm] for r in rows if r[arm]]
    groups = {g: totals([x["scores"][m][g] for x in sub]) for g in GROUPS}
    overall = totals(list(groups.values()))
    meta = {
        "arm": arm,
        "policy": m,
        "n": len(rows),
        "rejected": len(rows) - len(sub),
        "no_match": sum(not x["matched"] for x in sub),
        "missing": sum(r["n_gt"] for r in rows) - overall["matched"],
        "unmatched": sum(r["unmatched"] for r in sub),
    }
    result = []
    for g, t in {"all": overall, **groups}.items():
        result.append(
            {
                **meta,
                "group": g,
                **{k: v for k, v in t.items() if k not in ("saved", "persistent")},
                "saved_um": round(1000 * t["saved"]),
                "persistent_um": round(1000 * t["persistent"]),
            }
        )
    x = np.zeros((len(rows), 2))
    for i, r in enumerate(rows):
        if r[arm]:
            values = totals(list(r[arm]["scores"][m].values()))
            x[i] = values["net"], values["saved"]
    np.testing.assert_allclose(x.sum(0), [overall["net"], overall["saved"]], atol=1e-8)
    return result, x


def tables(rows):
    if [r["rank"] for r in rows] != list(range(1, 501)):
        raise ValueError("Wrong population")
    out = []
    pairs = []
    gate = []
    for arm in src.ARMS:
        v = {}
        for m in methods(arm):
            summary, v[m] = aggregate(rows, arm, m)
            out.extend(summary)
        baseline = v["projected"]
        for m, z in v.items():
            if m == "projected":
                continue
            delta = z - baseline
            for name, d, (mid, lo, hi) in zip(
                ("net", "mm"), delta.T, interval(delta), strict=True
            ):
                pairs.append(
                    {
                        "arm": arm,
                        "policy": m,
                        "metric": name,
                        "n": 500,
                        "up": int((d > 1e-8).sum()),
                        "down": int((d < -1e-8).sum()),
                        "diff_millionths": int(mid),
                        "lo": int(lo),
                        "hi": int(hi),
                    }
                )
            if m in src.MODES:
                full = baseline[:, 1].sum()
                gate.append(
                    {
                        "arm": arm,
                        "policy": m,
                        "positive": int(full > 0),
                        "lost_quarter": int(full > 0 and z[:, 1].sum() < 0.75 * full),
                    }
                )
    return {
        "partial_directed.csv": out,
        "partial_directed_pairs.csv": pairs,
        "partial_progress.csv": gate,
    }


def run(val, adr, refs, root, published):
    base.private(root)
    studies = {
        src.STUDY: BLIND,
        prev.STUDY: digest(root / prev.STUDY / "all/done.json"),
    }
    arc = [
        (root / k, prev.old.prior.cross.prev.bind(root / k, h))
        for k, h in studies.items()
    ]
    tag = read(root / prev.STUDY / "protocol.json")
    hashes, get, _, cases, texts, truth = base.load_sources(val, adr, refs)
    if (
        tag["archives"][src.STUDY] != BLIND
        or tag["code"] != digest(Path(prev.__file__))
        or tag["sources"] != hashes
    ):
        raise ValueError("Changed partial grading")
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
                "score_stitch_program",
                "score_rule_recovery",
                "solve_local_seam_graph",
            )
        ),
        "dependencies": [digest(Path(x.__file__)) for x in (checks, signed, src)],
        "seamline": digest(Path("sewable/check/seamline.py")),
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
            pred, partial = [base.archive(p, idx, i) for p, idx in arc]
            draw, history, original = get(i)
            ref = truth[i - 1]
            if not (
                partial["input"][0] == sig[0]
                and pred["input"] == original["draw8"]
                and all(
                    cases[i - 1][k] == ref[k]
                    for k in ("design_id", "garment_id", "images")
                )
            ):
                raise ValueError("Unpaired drawings")
            target = base.reference(ref)
            labels = rule.expected(*target)
            rows.append(
                {
                    "rank": i,
                    "input": sig,
                    "n_gt": len(labels),
                    **{
                        k: case(
                            k,
                            texts[k][i - 1],
                            draw["drawings"][k],
                            history,
                            target,
                            labels,
                            pred["arms"][k],
                            partial[k],
                        )
                        for k in src.ARMS
                    },
                }
            )
            if i % 50 == 0:
                print(i, flush=True)
        src.writer.save(out, part, rows, published, tables(rows) if n == 500 else None)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ("val", "adr", "refs", "root"):
        cli.add_argument(name, type=Path)
    cli.add_argument("--published", action="store_true")
    run(**vars(cli.parse_args()))
