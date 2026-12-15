"""Test whether the paired grammar and tokenizer admit known external patterns, without generation."""

import argparse
import copy
import json
from collections import Counter
from pathlib import Path

from direct_gather_mode import finish
from draw_external_fronts import FAMILIES, SAMPLE, N
from draw_port_stream import checked
from guard_cut_geometry import failures
from measure_external_fronts import jacket, key, reference
from predict_stitch_program import digest, read, record_json
from prepare_stitch_8b import MODEL
from score_stitch_program import ERRORS, parse_output
from seam_fragments import signature
from stitch_greedy import Greedy
from stitch_prefix import Prefix
from stitch_topology import decoded

from sewable.eval.metrics import _geoms, chamfer_2d, match_panels, stitch_f1
from sewable.gen.schema import geometry_text
from sewable.gen.stitch_program import ARMS, compact
from sewable.gen.train import load_config, load_processor

PREVIOUS = "ef003c2257f40ebc06fcf6646f482a63642bbd8d57a868a27b66043074bc3a31"
GRADES = "f1c1aabae262a5df0849bdf6935b5a7174d01f4d73cff8a3c53663e31f9d55df"


def archived(root, sha):
    done = root / "all/done.json"
    manifest = root / "protocol.json"
    if digest(done) != sha or read(done)["source"] != digest(manifest):
        raise ValueError("Changed external archive")
    return read(manifest), read(done)["files"]


def population(pred):
    proto, files = archived(pred, PREVIOUS)
    cases = proto["cases"]
    if [(v["family"], v["slot"]) for v in cases] != [
        (f, j) for j in range(SAMPLE) for f in FAMILIES
    ]:
        raise ValueError("Unexpected external order")
    return cases, files


def tokens(guard, text, arm):
    ids = guard.tok.encode(text, add_special_tokens=False)
    pieces = [guard.piece(t) for t in ids]
    node = Prefix(arm)
    if (
        not all(pieces)
        or "".join(pieces) != text
        or len(ids) + 1 > 8192
        or not all(node.feed(p) for p in pieces)
        or not node.done
    ):
        raise ValueError("Unreachable token sequence")
    return len(ids)


def links(p):
    return Counter(tuple(sorted((tuple(s.a), tuple(s.b)))) for s in p.stitches)


def diagnose(g, q):
    # Panel names and edge indices are known here only because we supplied g.
    if (
        set(g.panels) != set(q.panels)
        or links(q) != links(g)
        or key(decoded(g)) != key(decoded(q))
    ):
        raise ValueError("Changed source stitching")
    n = len(g.stitches)
    match = match_panels(q, g)
    ident = {"pairs": [(k, k, 0) for k in g.panels]}
    fixed = stitch_f1(q, g, matching=ident)["tp"]
    hit = stitch_f1(q, g, matching=match)["tp"]
    reverse = copy.copy(q)
    reverse.panels = dict(reversed(list(q.panels.items())))
    rev = stitch_f1(reverse, g)["tp"]
    source = stitch_f1(g, g)["tp"]
    gt = {v.name: v.samples for v in _geoms(g, 2.0, "centroid")}
    original = sum(
        chamfer_2d(a.samples, gt[a.name]) for a in _geoms(q, 2.0, "centroid")
    )
    gap = original - sum(c for _, _, c in match["pairs"])
    if gap < -1e-8:
        raise ValueError("Nonminimal assignment")
    tie = abs(gap) <= 1e-8
    return {
        "address": 1,
        "self_complete": int(source == n),
        "complete": int(hit == n),
        "matched": hit,
        "fixed_complete": int(fixed == n),
        "fixed_matched": fixed,
        "reverse_complete": int(rev == n),
        "order_sensitive": int(rev != hit),
        "tied_loss": int(hit < n and fixed == n and tie),
        "strict_loss": int(hit < n and fixed == n and not tie),
        "edge_loss": int(hit < n and fixed < n),
        "cut": int(not failures(q)),
    }


def one(case, input_hash, guards):
    g, h, error = reference(case)
    if (
        g is None
        or error
        or h != input_hash
        or jacket(g) != (case["family"] == "jacket_sleeveless")
    ):
        raise ValueError("External reference changed")
    row = {
        "family": case["family"],
        "stitches": len(g.stitches),
        "source_cut": int(not failures(g)),
    }
    obj = json.loads(geometry_text(g))
    for arm in ARMS:
        # Equalities are placeholders for testing serialization only.
        text = compact(
            obj if arm == "geometry" else {**obj, "relations": [0] * len(g.stitches)}
        )
        try:
            row[arm + "_tokens"] = tokens(guards[arm], text, arm)
            q, ops, _ = parse_output(text, arm)
            if arm == "program" and (ops is None or len(ops) != len(g.stitches)):
                raise ValueError("Incomplete program")
        except ERRORS as exc:
            row[arm + "_error"] = type(exc).__name__
            continue
        row[arm] = 1
        if arm == "geometry":
            row.update(diagnose(g, q))
        elif links(g) != links(q):
            raise ValueError("Program changed joins")
    return row


def tables(rows):
    result = []
    for f in ("all", *FAMILIES):
        group = [r for r in rows if f == "all" or r["family"] == f]
        row = {"support": f, "n": len(group)}
        for k in (
            "stitches",
            "source_cut",
            "geometry",
            "program",
            "address",
            "self_complete",
            "complete",
            "matched",
            "fixed_complete",
            "fixed_matched",
            "reverse_complete",
            "order_sensitive",
            "tied_loss",
            "strict_loss",
            "edge_loss",
            "cut",
        ):
            row[k] = sum(r.get(k, 0) for r in group)
        for k in ARMS:
            row[k + "_max"] = max(r.get(k + "_tokens", 0) for r in group)
        result.append(row)
    return {"capacity.csv": result}


def run(study, pred, grade, out, first):
    if not out.resolve().is_relative_to((Path.home() / "sim_outputs").resolve()):
        raise ValueError("Private directory required")
    cases, pf = population(pred)
    meta, gf = archived(grade, GRADES)
    if meta["pred"] != digest(pred / "protocol.json"):
        raise ValueError("Wrong external grades")
    cfg = load_config(study / "paired/geometry.json")
    token = Path(cfg["model"]["id"]) / "tokenizer.json"
    if digest(token) != read(MODEL)["files"]["tokenizer.json"]:
        raise ValueError("Wrong tokenizer")
    tok = load_processor(cfg).tokenizer
    guards = {arm: Greedy(tok, arm, 1) for arm in ARMS}
    out.mkdir(exist_ok=True, parents=True)
    record_json(
        out / "protocol.json",
        {
            "code": digest(Path(__file__)),
            "old": PREVIOUS,
            "grade": GRADES,
            "tokenizer": digest(token),
            "helpers": signature(
                (
                    "measure_external_fronts",
                    "draw_external_fronts",
                    "score_stitch_program",
                    "stitch_prefix",
                    "stitch_greedy",
                    "stitch_topology",
                    "guard_cut_geometry",
                )
            ),
            "libraries": {
                k: digest(Path("sewable") / (k + ".py"))
                for k in ("gen/schema", "gen/stitch_program", "eval/metrics")
            },
        },
    )
    stamp = digest(out / "protocol.json")
    pilot = None if first else read(out / "first/done.json")
    files = {}
    rows = []
    for i, c in enumerate(cases[: N if first else N * SAMPLE], 1):
        old = checked(grade, gf, i)
        name = f"case_{i:03d}.json"
        if old["blind"] != pf[name] or old["family"] != c["family"]:
            raise ValueError("Wrong reference index")
        row = one(c, old["input"], guards)
        if pilot and i <= N and pilot["files"][name] != digest(out / name):
            raise ValueError("Pilot drift")
        record_json(
            out / name,
            {"source": stamp, "rank": i, "reference": gf[name], "result": row},
        )
        files[name] = digest(out / name)
        rows.append(row)
    finish(out, "first" if first else "all", files, tables(rows))
    print(tables(rows)["capacity.csv"][0])


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    for name in ("study", "pred", "grade", "out"):
        ap.add_argument(name, type=Path)
    ap.add_argument("--first", action="store_true")
    run(**vars(ap.parse_args()))
