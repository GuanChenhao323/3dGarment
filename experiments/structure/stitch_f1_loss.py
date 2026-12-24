"""Account for every lost unit of paired stitch F1 without changing the matcher."""

import argparse
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from predict_stitch_program import digest, read, record_json
from summarize_visual_mates import interval

from experiments.structure import paired8_direction as prev
from experiments.structure.predict_pinned_resize import bind

base = prev.base
SPEC = Path("docs/stitch-f1-loss.md")
STUDY = "stitch_f1_loss"
PARENT = "0b4696febae1c7203d3e8bf0fce3e653bca8643e165e3464319df68844433150"
ARMS = ("geometry_raw", "geometry_procedure", "program_raw", "program_emitted")
STAGES = ("rejection", "count", "degrees", "panels", "pairs", "edges")
MODES = ("plain", "flip")
CONTRASTS = ((3, 0), (3, 1), (2, 0), (3, 2))


def ports(stitches):
    keys = [tuple(v) for s in stitches for v in (s.a, s.b)]
    if len(set(keys)) != len(keys):
        raise ValueError("Reused endpoint")
    return Counter(x[0] for x in keys)


def capacity(left, right, panels, oriented):
    def cells(data, renaming):
        out = defaultdict(list)
        for s in data:
            a, b = tuple(s.a), tuple(s.b)
            if renaming is not None and (a[0] not in renaming or b[0] not in renaming):
                continue
            x, y = (
                (renaming[a[0]], renaming[b[0]])
                if renaming is not None
                else (a[0], b[0])
            )
            if x > y:
                x, y, a, b = y, x, b, a
            out[x, y, int(s.flip) if oriented else 0].append((a, b))
        return out

    a, b = cells(left, panels), cells(right, None)
    witness = {}
    cap = 0
    for key in a.keys() & b.keys():
        n = min(len(a[key]), len(b[key]))
        cap += n
        for s, t in zip(a[key][:n], b[key][:n], strict=True):
            for x, y in zip(s, t, strict=True):
                if panels[x[0]] != y[0]:
                    raise ValueError("Panel mismatch")
                witness[x] = y
    if len(witness) != len(set(witness.values())) or len(witness) != 2 * cap:
        raise ValueError("Invalid witness")
    return cap, witness


def bounds(left, right, panels):
    a, b = ports(left), ports(right)
    if len(set(panels.values())) != len(panels):
        raise ValueError("Noninjective panels")
    da, db = (sorted(x.values(), reverse=True) for x in (a, b))
    k = max(len(da), len(db))
    free = (
        sum(
            min(i, j)
            for i, j in zip(
                da + [0] * (k - len(da)), db + [0] * (k - len(db)), strict=True
            )
        )
        // 2
    )
    fixed = sum(min(a[i], b[j]) for i, j in panels.items()) // 2
    return [min(len(left), len(right)), free, fixed]


def measure(p, gt, links, prior):
    panels = {a: b for a, b, _ in prev.metrics.match_panels(p, gt)["pairs"]}
    mapping, wrong, n = prev.address(p, gt, links)
    if n != prior["matched"] or len(wrong) != prior["wrong_flip"]:
        raise ValueError("Wrong endpoint counts")
    if not all(panels.get(x[0]) == y[0] for x, y in mapping.items()):
        raise ValueError("Different panel assignment")
    m, t = len(p.stitches), len(gt.stitches)
    chain = bounds(p.stitches, gt.stitches, panels)
    record = {"panels": panels, "total": m + t}
    for mode in MODES:
        flip = mode == "flip"
        room, witness = capacity(p.stitches, gt.stitches, panels, flip)
        hits = n - int(flip) * len(wrong)
        values = chain + [room, hits]
        if values != sorted(values, reverse=True) or hits < 0:
            raise ValueError("Non-nested values")
        if prev.ppm(hits, m, t) != prior["flip_f1_ppm" if flip else "f1_ppm"]:
            raise ValueError("F1 drift")
        record[mode] = {"levels": values, "witness": sorted(witness.items())}
    return record


def audit(draw, grade, prior, texts, i, ref):
    gt = base.reference(ref)[0]
    result = {}
    for arm, policy in (("geometry", "procedure"), ("program", "emitted")):
        k = arm + "_raw"
        h = arm + "_" + policy
        raw = prior["scores"][k]
        post = prior["scores"][h]
        if raw["rejected"] != post["rejected"]:
            raise ValueError("Changed rejection")
        if raw["rejected"]:
            result[k] = result[h] = None
            continue
        p = base.parse_output(texts[arm][i - 1], arm)[0]
        trace = grade["proof"][arm]
        result[k] = measure(p, gt, trace["initial"], raw)
        q, _ = base.reconstruct(p, draw["drawings"][arm]["variants"], policy)
        logs = trace["post"]
        owner = logs[policy].get("owner", policy)
        result[h] = measure(q, gt, logs[owner]["correspondence"], post)
        if (
            result[h]["plain"]["levels"][:2] != result[k]["plain"]["levels"][:2]
            or result[h]["total"] != result[k]["total"]
        ):
            raise ValueError("Structure changed during projection")
    return result


def losses(r, mode):
    if r is None:
        return np.array([1.0, 0.0, 0.0, 0.0, 0.0, 0.0])
    values = np.asarray(r[mode]["levels"]) * 2 / r["total"]
    return -np.diff(np.r_[1.0, 1.0, values])


def tables(rows):
    if [r["rank"] for r in rows] != list(range(1, 501)):
        raise ValueError("Denominator")
    scores = []
    pairs = []
    for group, size in (("all", 500), ("accepted", 452)):
        sub = [r["arms"] for r in rows if group == "all" or all(r["arms"].values())]
        if len(sub) != size:
            raise ValueError("Changed joint support")
        for mode in MODES:
            data = {}
            for k in ARMS:
                v = np.stack([losses(r[k], mode) for r in sub])
                data[k] = np.column_stack((v, v[:, :5].sum(axis=1), 1 - v.sum(axis=1)))
                names = (*STAGES, "through_pairs", "score")
                scores.append(
                    {
                        "group": group,
                        "mode": mode,
                        "n": size,
                        "arm": k,
                        **{
                            key: round(val * 1e6)
                            for key, val in zip(names, data[k].mean(0), strict=True)
                        },
                    }
                )
            for l, r in CONTRASTS:
                a, b = ARMS[l], ARMS[r]
                delta = data[b] - data[a]
                delta[:, -1] *= -1
                np.testing.assert_allclose(
                    delta[:, :6].sum(axis=1), delta[:, -1], atol=1e-14
                )
                for key, (m, lo, hi) in zip(names, interval(delta), strict=True):
                    pairs.append(
                        {
                            "group": group,
                            "mode": mode,
                            "n": size,
                            "method": a,
                            "control": b,
                            "term": key,
                            "diff_ppm": int(m),
                            "lo": int(lo),
                            "hi": int(hi),
                        }
                    )
    return {"stitch_f1_loss.csv": scores, "stitch_f1_terms.csv": pairs}


def run(val, adr, refs, root, published):
    base.private(root)
    folder = root / prev.STUDY
    idx = bind(folder, PARENT)
    hashes, get, _raw, cases, texts, truth = base.load_sources(val, adr, refs)
    t = read(folder / "protocol.json")
    if (
        t["code"] != digest(Path(prev.__file__))
        or t["refs"] != digest(refs)
        or t["sources"] != hashes
        or t["validation"] != base.DEVELOPMENT
    ):
        raise ValueError("Prior study changed")
    stamp = {
        "code": digest(Path(__file__)),
        "spec": digest(SPEC),
        "prior": PARENT,
        "helpers": base.signature(
            (
                "paired8_transfer",
                "summarize_visual_mates",
                "score_stitch_program",
                "grade_stitch_addresses",
            )
        ),
        "matcher": digest(Path(prev.metrics.__file__)),
    }
    out = root / STUDY
    if not published:
        out.mkdir(exist_ok=True)
        record_json(out / "protocol.json", stamp)
    if read(out / "protocol.json") != stamp:
        raise ValueError("Protocol changed")
    for part, n in (("first", 8), ("all", 500)):
        rows = []
        for i in range(1, n + 1):
            draw, grade, sig = get(i)
            prior = base.archive(folder, idx, i)
            if (
                prior["input"] != sig
                or cases[i - 1]["design_id"] != truth[i - 1]["design_id"]
            ):
                raise ValueError("Different input")
            rows.append(
                {
                    "rank": i,
                    "input": idx[f"case_{i:03d}.json"],
                    "arms": audit(draw, grade, prior, texts, i, truth[i - 1]),
                }
            )
            if i % 50 == 0:
                print(i, flush=True)
        prev.model.save(out, part, rows, published, tables(rows) if n == 500 else None)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ("val", "adr", "refs", "root"):
        cli.add_argument(name, type=Path)
    cli.add_argument("--published", action="store_true")
    run(**vars(cli.parse_args()))
