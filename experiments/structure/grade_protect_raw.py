"""Recheck both protected readers using the original fixed correspondence and independent rematch."""

import argparse
from pathlib import Path

import numpy as np
from predict_stitch_program import digest, read, record_json
from summarize_visual_mates import interval

from experiments.structure import grade_exchange_primary as old
from experiments.structure import protect_raw as src

base = src.base
m = old.m
FIELDS = old.g.FIELDS
SPEC = src.SPEC
STUDY = "grade_protect_raw"
CONTROL = "6502565800705983ccf5beb2ca58e82984e65689d46b1f53fbec39b6b2b3218b"
MODES = ("original", *src.MODES)


def rescore(text, item, p, z, labels, links, refs, start):
    pos = {k: y.vertices.tolist() for k, y in z.panels.items()}
    motion = base.displacement(p, z)
    variants = {
        k: {**r, "vertices": pos, "motion": motion} if "owner" not in r else r
        for k, r in item["variants"].items()
    }
    rows, proof = m.prev.grade.assess(
        text, "program", {**item, "variants": variants}, labels
    )
    if base.compact(proof["initial"]) != base.compact(links):
        raise ValueError("Changed original transfer")
    end = m.evaluate(z, refs)
    d = m.totals([m.changes(start[k], end[k]) for k in refs])
    return rows, proof["post"], d


def assess(choice, prior, control, text, item, history, ref):
    if choice is None:
        if prior or control or "invalid" not in item:
            raise ValueError("Changed rejection")
        return None
    out = {}
    cache = {}
    triggers = any(choice[k]["trigger"] for k in src.READERS)
    if triggers:
        p = base.parse_output(text, "program")[0]
        target = base.reference(ref)
        links = history["proof"]["program"]["initial"]
        refs = m.recover(p, target[0], m.rule.expected(*target), links)
        start = m.evaluate(p, refs)
        q = {k: base.reconstruct(p, item["variants"], k) for k in src.READERS}
    for k in src.READERS:
        plan = choice[k]
        baseline = control[k]
        if baseline[FIELDS.index("own")] != plan["own"] or plan["trigger"] != int(
            bool(plan["alerts"]) and not plan["own"]
        ):
            raise ValueError("Changed trigger")
        arm = {"original": baseline, "trigger": plan["trigger"], "veto": {}}
        if plan["trigger"]:
            full, ops = q[k]
            source = src.proj.restore(p, full, {tuple(i) for i in prior[k]["keep"]})
        for mode in src.MODES:
            if not plan["trigger"]:
                arm[mode] = baseline
                continue
            u = plan[mode]
            arm["veto"][mode] = u["veto"]
            keep = {tuple(i) for i in u["keep"]}
            z = src.proj.restore(p, source, keep)
            if not src.proj.travel(z, source) or any(
                src.losses(p, z, v[1])[1] for v in q.values()
            ):
                raise ValueError("Protection drift")
            key = base.compact({n: a.vertices.tolist() for n, a in z.panels.items()})
            if key not in cache:
                cache[key] = rescore(text, item, p, z, target, links, refs, start)
            rows, proof, total = cache[key]
            x = rows[k]
            t = history["results"]["program_" + k]
            if any(
                t[l] != x[l]
                for l in (
                    "correct",
                    "full_rule",
                    "matched",
                    "complete",
                    "n_pred",
                    "n_gt",
                )
            ) or x["own_bad"] != int(sum(src.proj.errors(z, ops) > 3)):
                raise ValueError("Commands changed")
            arm[mode] = old.vector(x, total)
            arm[mode + "_proof"] = proof
        out[k] = arm
    return out


def passes(now, before, losses):
    a, b = now["emitted"], before["emitted"]
    return int(
        not losses
        and all(now[k]["cut"] <= before[k]["cut"] for k in src.READERS)
        and a["t2"] >= b["t2"]
        and a["directed"] >= b["directed"]
        and a["saved"] >= 0.9 * b["saved"]
        and a["broken"] <= b["broken"] - 15
    )


def tables(rows):
    if [r["rank"] for r in rows] != list(range(1, 501)) or sum(
        r["result"] is None for r in rows
    ) != 32:
        raise ValueError("Wrong population")
    summaries = []
    pairs = []
    gate = []
    index = {}
    values = {}
    for mode in MODES:
        index[mode] = {}
        for k in src.READERS:
            seq = [r["result"][k] if r["result"] else None for r in rows]
            z = np.array([x[mode] if x else np.zeros(len(FIELDS)) for x in seq])
            values[mode, k] = z
            r = dict(zip(FIELDS, z.sum(axis=0), strict=True))
            index[mode][k] = r
            summaries.append(
                {
                    "policy": mode,
                    "primary": k,
                    "n": 500,
                    "rejected": 32,
                    "changed": sum(x["trigger"] for x in seq if x)
                    if mode != "original"
                    else 0,
                    "veto": sum(bool(x["veto"].get(mode)) for x in seq if x),
                    **{l: int(r[l]) for l in FIELDS if l not in ("iou", "f1", "saved")},
                    "iou_ppm": round(r["iou"] * 2000),
                    "f1_ppm": round(r["f1"] * 2000),
                    "saved_um": round(r["saved"] * 1000),
                }
            )
        a, b = src.READERS
        lost = 0
        comparisons = [((mode, a), (mode, b))]
        if mode != "original":
            comparisons += [((mode, k), ("original", k)) for k in src.READERS]
        for left, right in comparisons:
            diff = values[left] - values[right]
            for field, d, (avg, lo, hi) in zip(
                FIELDS, diff.T, interval(diff), strict=True
            ):
                if left[1] == right[1] and field in ("verified", "joint"):
                    lost += int((d < 0).sum())
                pairs.append(
                    {
                        "a": "_".join(left),
                        "b": "_".join(right),
                        "metric": field,
                        "n": 500,
                        "up": int((d > 1e-9).sum()),
                        "down": int((d < -1e-9).sum()),
                        "diff_millionths": int(avg),
                        "lo": int(lo),
                        "hi": int(hi),
                    }
                )
        if mode != "original":
            gate.append(
                {
                    "policy": mode,
                    "loss_events": lost,
                    "protect": passes(index[mode], index["original"], lost),
                    "emitted": old.prefer(index[mode][a], index[mode][b]),
                    "procedure": old.prefer(index[mode][b], index[mode][a]),
                }
            )
    return {
        "protect_scores.csv": summaries,
        "protect_pairs.csv": pairs,
        "protect_gate.csv": gate,
    }


def run(val, adr, refs, root, published):
    base.private(root)
    studies = {
        src.STUDY: digest(root / src.STUDY / "all/done.json"),
        old.STUDY: CONTROL,
        src.parent.STUDY: src.ARCHIVES[src.parent.STUDY],
    }
    arc = [(root / k, src.src.bind(root / k, h)) for k, h in studies.items()]
    pred = read(root / src.STUDY / "protocol.json")
    if (
        pred["code"] != digest(Path(src.__file__))
        or pred["spec"] != digest(SPEC)
        or pred["archives"] != src.ARCHIVES
    ):
        raise ValueError("Changed selection")
    hashes, get, _, cases, texts, truth = base.load_sources(val, adr, refs)
    if (
        pred["draw"] != hashes["draw8"]
        or read(root / old.STUDY / "protocol.json")["sources"] != hashes
    ):
        raise ValueError("Different predictions")
    stamp = {
        "code": digest(Path(__file__)),
        "spec": digest(SPEC),
        "archives": studies,
        "sources": hashes,
        "refs": digest(refs),
        "dependencies": [
            digest(Path(y.__file__)) for y in (old, src, m, m.prev, m.prev.grade, base)
        ],
    }
    out = root / STUDY
    if not published:
        out.mkdir(exist_ok=True)
        record_json(out / "protocol.json", stamp)
    if read(out / "protocol.json") != stamp:
        raise ValueError("Different protocol")
    for part, n in (("first", 8), ("all", 500)):
        rows = []
        for i in range(1, n + 1):
            key = f"case_{i:03d}.json"
            sig = [idx[key] for _, idx in arc]
            choice, grade, prior = [base.archive(p, idx, i) for p, idx in arc]
            draw, history, _ = get(i)
            ref = truth[i - 1]
            if (
                grade["input"][0] != sig[2]
                or choice["input"][0] != sig[2]
                or any(
                    cases[i - 1][k] != ref[k]
                    for k in ("design_id", "garment_id", "images")
                )
            ):
                raise ValueError("Different input")
            result = assess(
                choice["methods"],
                prior["methods"],
                grade["scores"],
                texts["program"][i - 1],
                draw["drawings"]["program"],
                history,
                ref,
            )
            rows.append({"rank": i, "input": sig, "result": result})
            if i % 50 == 0:
                print(i, flush=True)
        src.writer.save(out, part, rows, published, tables(rows) if n == 500 else None)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ("val", "adr", "refs", "root"):
        cli.add_argument(name, type=Path)
    cli.add_argument("--published", action="store_true")
    run(**vars(cli.parse_args()))
