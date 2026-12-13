"""Reference-only support of panel-block recombination with typed live seam boundaries."""

import argparse
import json
from itertools import pairwise
from pathlib import Path

import numpy as np
from anonymous_pattern import CLOSE, END, FREE, NEXT, OPEN, context, supervision
from audit_stitch_novelty import records
from compare_vertex_transfer import inputs
from direct_gather_mode import finish
from draw_port_stream import checked
from predict_stitch_program import digest, read, record_json
from probe_opening_bits import canonical
from score_coupled_images import cohort
from seam_fragments import signature
from stitch_topology import structure as graph

from sewable.gen.stitch_program import compact
from sewable.gen.train import target_of


def parse(tokens, free):
    context(tokens)
    words = []
    live = []
    states = [()]
    word = []
    for k in canonical(tokens):
        if k in (NEXT, END):
            words.append(tuple(word))
            states.append(tuple(live))
            word = []
            continue
        if k >= CLOSE:
            live.pop(-(k - CLOSE + 1))
        elif k >= OPEN:
            live.append(k - OPEN)
        if k != FREE or free:
            word.append(k)
    if live or word:
        raise ValueError("Unclosed")
    return tuple(words), tuple(states)


def segments(path):
    w, s = path
    for i in range(len(w)):
        for j in range(i + 1, len(w) + 1):
            # An internal block may come from any panel range, including an end.
            yield i, j, (s[i], w[i:j])


def index(paths):
    head = {}
    tail = {}
    body = {}
    whole = {}
    for r, path in enumerate(paths):
        w, _ = path
        if w in whole:
            continue
        whole[w] = r
        for i, j, key in segments(path):
            body.setdefault(key, (r, i, j))
            if not i:
                head.setdefault(w[:j], (r, i, j))
            if j == len(w):
                tail.setdefault(key, (r, i, j))
    return whole, head, tail, body


def join(target, a, b):
    w, s = target
    for k in range(1, len(w)):
        left = a[1].get(w[:k])
        right = b[2].get((s[k], w[k:]))
        if left and right:
            return [left, right]
    return []


def chain(target, db):
    w, _ = target
    best = {0: []}
    for i, j, key in segments(target):
        if i not in best:
            continue
        if not i and j == len(w):
            block = (db[0][w], 0, j) if w in db[0] else None
        elif not i:
            block = db[1].get(w[:j])
        elif j == len(w):
            block = db[2].get(key)
        else:
            block = db[3].get(key)
        if block and (j not in best or len(best[i]) + 1 < len(best[j])):
            best[j] = best[i] + [block]
    return best.get(len(w), [])


def rebuild(target, blocks, banks):
    w, s = target
    result = ()
    for (r, i, j), src in zip(blocks, banks, strict=True):
        seq, states = src[r]
        if states[i] != s[len(result)]:
            raise ValueError("Wrong inlet")
        result += seq[i:j]
        if states[j] != s[len(result)]:
            raise ValueError("Wrong outlet")
    if w != result:
        raise ValueError("Changed actions")


def audit(target, train, db, beam):
    c = index(beam)
    t = chain(target, db)
    if t:
        rebuild(target, t, [train] * len(t))
    out = {"train": t, "beam": c[0].get(target[0])}
    for key, a, b, x, y in (
        ("bb", c, c, beam, beam),
        ("bt", c, db, beam, train),
        ("tb", db, c, train, beam),
    ):
        v = join(target, a, b)
        if v:
            rebuild(target, v, [x, y])
        out[key] = v
    if bool(join(target, db, db)) != (len(t) == 2) and len(t) != 1:
        raise ValueError("Inconsistent splice")
    return out


def summary(rows):
    table = []
    groups = [
        ("total", "all", rows),
        ("new_order", "all", [r for r in rows if r["novel"]]),
    ]
    hard = [r for r in rows if r["unseen"] and r["other"]]
    groups.extend(
        [
            ("unseen_other", "all", hard),
            ("unseen_other", "novel", [r for r in hard if r["novel"]]),
        ]
    )
    for tag, sub, g in groups:
        if not g:
            continue
        for key in ("exact", "oriented"):
            v = [r[key] for r in g]
            lengths = [len(z["train"]) for z in v]
            missed = [z for z in v if z["beam"] is None]
            table.append(
                {
                    "support": tag,
                    "subset": sub,
                    "method": key,
                    "n": len(hard) if tag == "unseen_other" else len(g),
                    "eligible": len(g),
                    "seen": lengths.count(1),
                    "two": lengths.count(2),
                    "more": sum(k > 2 for k in lengths),
                    "unreachable": lengths.count(0),
                    "beam": len(v) - len(missed),
                    "beam_splice": sum(bool(z["bb"]) for z in missed),
                    "beam_train": sum(bool(z["bt"]) for z in missed),
                    "train_beam": sum(bool(z["tb"]) for z in missed),
                    "either": sum(bool(z["bt"] or z["tb"] or z["bb"]) for z in missed),
                }
            )
    return table


def run(data, paired, refs, guide, structure, out, first):
    dm = read(data / "protocol.json")
    gm, gf = inputs(guide, "all", "guide_openings")
    sm, sf = inputs(structure, "all", "score_guided_openings")
    if (
        not out.resolve().is_relative_to(Path.home().resolve())
        or dm["paired"] != digest(paired / "paired.json")
        or sm["refs"] != digest(refs)
        or sm["pred"] != digest(guide / "protocol.json")
        or dm["files"]["shapes.npz"] != digest(data / "shapes.npz")
    ):
        raise ValueError("Different paths")
    with np.load(data / "shapes.npz", allow_pickle=False) as a:
        offsets = a["offsets"]
        steps = a["steps"][:, 0]
    if len(offsets) != 10001 or len(steps) != 843748:
        raise ValueError("Incomplete training")
    out.mkdir(parents=True, exist_ok=True)
    record_json(
        out / "protocol.json",
        {
            "code": digest(Path(__file__)),
            "helpers": {
                **sm["helpers"],
                **gm["helpers"],
                **signature(
                    (
                        "score_guided_openings",
                        "guide_openings",
                        "anonymous_pattern",
                        "probe_opening_bits",
                        "score_coupled_images",
                        "audit_stitch_novelty",
                        "stitch_topology",
                    )
                ),
            },
            "data": digest(data / "protocol.json"),
            "refs": digest(refs),
            "guide": digest(guide / "all/done.json"),
            "structure": digest(structure / "all/done.json"),
            "small": first,
        },
    )
    stamp = digest(out / "protocol.json")
    refs_ = cohort(paired, refs)
    examples = list(records(paired / "geometry.val.jsonl"))
    rows = []
    targets = []
    beams = []
    for i, ref in enumerate(refs_[: 8 if first else 500], 1):
        name = f"case_{i:03d}.json"
        g = checked(guide, gf, i)
        b = checked(structure, sf, i)
        if b["input"] != gf[name]:
            raise ValueError("Input drift")
        obj = json.loads(target_of(examples[i - 1]))
        if examples[i - 1]["garment_id"] != ref["garment_id"] or graph(obj) != graph(
            json.loads(ref["geometry_text"])
        ):
            raise ValueError("Reference graph mismatch")
        targets.append(supervision({**obj, "relations": [0] * len(obj["stitches"])})[1])
        beams.append([p["actions"] for m in ("plain", "open") for p in g[m]["beam"]])
        rows.append(
            {
                "rank": i,
                "source": stamp,
                "input": sf[name],
                "novel": b["novel"],
                "unseen": b["unseen"],
                "other": b["population"] == "other",
            }
        )
    for key in ("exact", "oriented"):
        full = key == "exact"
        train = [
            parse(steps[i:j].tolist(), full)
            for i, j in pairwise(offsets[:129] if first else offsets)
        ]
        db = index(train)
        for r, t, beam in zip(rows, targets, beams, strict=True):
            r[key] = audit(parse(t, full), train, db, [parse(z, full) for z in beam])
        del db
    files = {}
    table = summary(rows)
    if not first and [r["eligible"] for r in table[::2]] != [500, 62, 93, 54]:
        raise ValueError("Missing cohort")
    for r in rows:
        f = out / f"case_{r['rank']:03d}.json"
        record_json(f, json.loads(compact(r)))
        files[f.name] = digest(f)
    finish(out, "all", files, {"support.csv": table})


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    for k in ("data", "paired", "refs", "guide", "structure", "out"):
        ap.add_argument(k, type=Path)
    ap.add_argument("--first", action="store_true")
    run(**vars(ap.parse_args()))
