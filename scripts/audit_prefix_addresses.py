"""Upper bounds on rewiring sewn edges and first divergence in serial order."""

import argparse
import json
from collections import Counter
from pathlib import Path

from anonymous_pattern import CLOSE, END, FREE, NEXT, context, supervision
from audit_stitch_novelty import records
from beam_prefix import archive
from direct_gather_mode import finish
from draw_port_stream import checked
from grade_stitch_vertex import sealed
from predict_stitch_program import digest, read, record_json
from score_anonymous_beam import shape
from score_coupled_images import cohort
from score_prefix_beam import compare, maxima
from seam_fragments import signature
from solve_shared_lengths import groups
from stitch_topology import structure

from sewable.gen.train import target_of

CAUSES = ("reject", "same", "pointer", "opening", "direction", "boundary")


def capacity(graph):
    """Multisets with isolated panels and both endpoints of self stitches."""
    sizes, links = graph
    used = {u for a, b, _ in links for u in (a, b)}
    if len(used) != 2 * len(links):
        raise ValueError("Reused endpoint")
    rings = []
    for name, size in sizes.items():
        bits = tuple(int((name, i) in used) for i in range(size))
        rings.append(min(bits[j:] + bits[:j] for j in range(size)))
    if sum(map(sum, rings)) != len(used):
        raise ValueError("Missing endpoint")
    return sorted(map(sum, rings)), sorted(rings)


def divergence(truth, proposal):
    if proposal is None:
        return "reject"
    for a, b in zip(
        [t for t in truth if t != FREE], [t for t in proposal if t != FREE]
    ):
        if a == b:
            continue
        if a in (NEXT, END) or b in (NEXT, END):
            return "boundary"
        if min(a, b) >= CLOSE:
            return "pointer"
        if max(a, b) < CLOSE:
            return "opening"
        return "direction"
    # Complete streams each terminate with exactly one END.
    return "same"


def analyze(actions, tokens, target):
    context(tokens)
    graph = None if actions is None else shape(actions)
    score = compare(graph, target)
    degrees = rings = False
    if graph is not None:
        a, b = capacity(graph)
        c, d = capacity(target)
        degrees, rings = a == c, b == d
    cause = divergence(tokens, actions)
    if not (
        score["exact"] <= rings <= degrees <= score["both"]
        and score["oriented"] <= degrees
        and (cause != "same" or score["oriented"])
    ):
        raise ValueError("Broken nesting")
    return {**score, "degrees": int(degrees), "rings": int(rings), "cause": cause}


def evaluate(item, obj, old):
    target = structure(obj)
    tokens = supervision({**obj, "relations": [0] * len(obj["stitches"])})[1]

    def choice(path):
        return analyze(path["actions"] if path else None, tokens, target)

    primary = choice(item["one"][0] if item["one"] else None)
    beam = [choice(b) for b in item["beam"]]
    j = item["picks"]["mean"]
    mean = beam[j] if j is not None else choice(None)
    best = {
        **maxima(beam),
        **{k: max((v[k] for v in beam), default=0) for k in ("degrees", "rings")},
    }
    results = {"prefix": primary, "mean": mean, "any": best}
    for m, v in results.items():
        if any(v[k] != z for k, z in old[m].items()):
            raise ValueError("Archived score changed")
    return results


def summarize(rows):
    result = []
    first = []
    for name, g in [*groups(rows), ("new_order", [r for r in rows if r["novel"]])]:
        if not g:
            continue
        for method in ("prefix", "mean", "any"):
            subset = [r[method] for r in g]
            meta = {"support": name, "method": method, "n": len(g)}
            result.append(
                {
                    **meta,
                    **{
                        k: sum(r[k] for r in subset)
                        for k in (
                            "valid",
                            "both",
                            "degrees",
                            "oriented",
                            "rings",
                            "exact",
                        )
                    },
                }
            )
            if method != "any":
                for scope in ("all", "miss"):
                    counts = Counter(
                        v["cause"]
                        for v in subset
                        if scope == "all" or not v["oriented"]
                    )
                    first.append(
                        {
                            **meta,
                            "scope": scope,
                            "cases": sum(counts.values()),
                            **{k: counts[k] for k in CAUSES},
                        }
                    )
    return {"capacity.csv": result, "divergence.csv": first}


def run(paired, refs, beam, scores, out, first):
    part = "first" if first else "all"
    cfg, paths = archive(beam, part)
    prev = read(scores / "protocol.json")
    if (
        cfg["paired"] != digest(paired / "paired.json")
        or prev["refs"] != digest(refs)
        or prev["pred"] != digest(beam / "protocol.json")
        or prev["code"] != digest(Path(__file__).with_name("score_prefix_beam.py"))
        or read(scores / f"input_{part}.json")
        != {
            "source": digest(scores / "protocol.json"),
            "input": digest(beam / part / "done.json"),
        }
        or not out.resolve().is_relative_to(Path.home().resolve())
    ):
        raise ValueError("Changed inputs")
    files = sealed(scores, part)
    out.mkdir(exist_ok=True, parents=True)
    record_json(
        out / "protocol.json",
        {
            "code": digest(Path(__file__)),
            "helpers": signature(
                (
                    "anonymous_pattern",
                    "beam_prefix",
                    "score_anonymous_beam",
                    "score_prefix_beam",
                    "stitch_topology",
                    "audit_sewn_order",
                    "score_coupled_images",
                )
            ),
            "scores": digest(scores / "protocol.json"),
            "paired": cfg["paired"],
        },
    )
    stamp = digest(out / "protocol.json")
    record_json(
        out / f"input_{part}.json",
        {"source": stamp, "scores": digest(scores / part / "done.json")},
    )
    rows = []
    seals = {}
    cases = cohort(paired, refs)
    geom = list(records(paired / "geometry.val.jsonl"))
    for item, ref, case in zip(
        paths, cases[: len(paths)], geom[: len(paths)], strict=True
    ):
        obj = json.loads(target_of(case))
        if any(
            case[k] != ref[k] for k in ("design_id", "garment_id", "images", "split")
        ) or structure(obj) != structure(json.loads(ref["geometry_text"])):
            raise ValueError("Reference mismatch")
        i = item["rank"]
        old = checked(scores, files, i)
        row = {
            "source": stamp,
            "rank": i,
            "unseen": old["unseen"],
            "novel": old["novel"],
            **evaluate(item, obj, old),
        }
        f = out / f"case_{i:03d}.json"
        record_json(f, row)
        seals[f.name] = digest(f)
        rows.append(row)
    finish(out, part, seals, summarize(rows))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    for k in ("paired", "refs", "beam", "scores", "out"):
        ap.add_argument(k, type=Path)
    ap.add_argument("--first", action="store_true")
    run(**vars(ap.parse_args()))
