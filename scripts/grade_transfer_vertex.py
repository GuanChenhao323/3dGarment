"""Grade the projected-feature transfer and locate losses from structure to verification."""

import argparse
import json
from pathlib import Path

from draw_port_stream import checked
from grade_direct_control import aggregate
from grade_port_stream import FIELDS, RAW, evaluate
from grade_stitch_vertex import sealed
from predict_stitch_program import digest, read, record_json
from replay_vertex_t2 import METHODS, replay, summarize
from score_anonymous import inventory
from score_coupled_images import cohort
from score_stitch_program import reference
from seam_fragments import signature
from solve_shared_lengths import groups
from solve_stitch_vertex import RULES
from stitch_topology import contour_key, structure
from summarize_visual_mates import write
from transfer_vertex import METHODS as TRAIN
from transfer_vertex import helpers

from sewable.gen.stitch_program import compact

STEPS = (
    "exact",
    "exact_complete",
    "exact_directed",
    "exact_cut",
    "exact_stable",
    "exact_verified",
)


def same_methods(training, evaluation):
    # Drawings are keyed by method name. Preserve multiplicity when comparing inventories.
    return len(set(training)) == len(training) and sorted(training) == sorted(
        evaluation
    )


def sequence(exact, r):
    counts = [exact] + [
        exact * r[k]
        for k in ("complete", "directed", "cut_directed", "stable_cut", "verified")
    ]
    if counts != sorted(counts, reverse=True) or counts[-1] != r["exact_verified"]:
        raise ValueError("Inconsistent structure funnel")
    return dict(zip(STEPS, counts, strict=True))


def scores(rows):
    out = []
    for tag, g in groups(rows):
        for m in METHODS:
            raw = aggregate([r["checks"][m]["raw"] for r in g], RAW)
            for k in RULES:
                results = [r["checks"][m][k] for r in g]
                funnel = [sequence(r["exact"][m], r["checks"][m][k]) for r in g]
                out.append(
                    {
                        "support": tag,
                        "n": len(g),
                        "method": m,
                        "rule": k,
                        **{"raw_" + a: b for a, b in raw.items()},
                        **aggregate(results, FIELDS),
                        **{s: sum(v[s] for v in funnel) for s in STEPS[:-1]},
                    }
                )
    return out


def case(ref, item, target):
    truth = reference(ref)
    row = {"exact": {}, "checks": {}, "proof": {}}
    topology = None
    for m in METHODS:
        entry = item[m]
        d = entry["drawing"]
        exact = 0
        if d["status"] == "ok":
            graph = structure(d["geometry"])
            if topology is not None and graph != topology:
                raise ValueError("Different generated pairings")
            topology = graph
            exact = int(contour_key(*graph) == target)
        row["exact"][m] = exact
        stats, proof = evaluate(ref, target, truth, entry, exact)
        row["checks"][m] = stats
        row["proof"][m] = proof
        row[m] = replay(
            d,
            entry["solutions"],
            proof["initial"],
            stats["raw"],
            stats,
            item["rules"],
            len(truth[0].stitches),
        )
    return row


def run(paired, refs, pred, out, first):
    if not out.resolve().is_relative_to(Path.home().resolve()):
        raise ValueError("Home only")
    part = "first" if first else "all"
    meta = read(pred / "protocol.json")
    files = sealed(pred, part)
    n = 8 if first else 500
    if (
        not same_methods(TRAIN, METHODS)
        or len(files) != n
        or (meta["small"] and not first)
        or meta["code"] != digest(Path(__file__).with_name("transfer_vertex.py"))
        or meta["helpers"] != helpers()
        or meta["paired"] != digest(paired / "paired.json")
    ):
        raise ValueError("Changed inputs")
    out.mkdir(exist_ok=True, parents=True)
    record_json(
        out / "protocol.json",
        {
            "code": digest(Path(__file__)),
            "helpers": signature(
                (
                    "draw_port_stream",
                    "grade_port_stream",
                    "grade_direct_control",
                    "replay_vertex_t2",
                    "replay_t2_sources",
                    "run_free_boundary",
                    "score_stitch_vertex",
                    "grade_stitch_vertex",
                    "score_anonymous",
                    "score_joint_runs",
                    "score_stitch_program",
                    "score_coupled_images",
                    "rematch_coupled_images",
                    "guard_cut_geometry",
                    "solve_shared_lengths",
                    "summarize_visual_mates",
                    "stitch_topology",
                )
            ),
            "input": digest(pred / "protocol.json"),
            "refs": digest(refs),
            "checks": {
                k: digest(Path("sewable/eval") / k)
                for k in ("metrics.py", "sewability.py")
            },
        },
    )
    stamp = digest(out / "protocol.json")
    train, library = inventory(paired, False)
    result = {}
    rows = []
    for i, ref in enumerate(cohort(paired, refs)[:n], 1):
        name = f"case_{i:03d}.json"
        source = checked(pred, files, i)
        target = contour_key(*structure(json.loads(ref["geometry_text"])))
        unseen = int(target not in library)
        if ref["design_id"] in train:
            raise ValueError("Training overlap")
        path = out / name
        if not path.exists():
            record_json(
                path,
                json.loads(
                    compact(
                        {
                            "rank": i,
                            "source": stamp,
                            "unseen": unseen,
                            "input": files[name],
                            **case(ref, source, target),
                        }
                    )
                ),
            )
        row = read(path)
        if (
            row["source"] != stamp
            or row["input"] != files[name]
            or row["rank"] != i
            or row["unseen"] != unseen
        ):
            raise ValueError("Changed result")
        del row["proof"]
        rows.append(row)
        result[name] = digest(path)
        if i % 25 == 0:
            print(i, flush=True)
    folder = out / part
    folder.mkdir(exist_ok=True)
    for key, table in zip(
        ("scores.csv", "summary.csv", "contrasts.csv"),
        (scores(rows), *summarize(rows)),
        strict=True,
    ):
        write(folder / key, table)
        result[part + "/" + key] = digest(folder / key)
    record_json(folder / "done.json", {"source": stamp, "files": result})
    print("complete", n, flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    for k in ("paired", "refs", "pred", "out"):
        ap.add_argument(k, type=Path)
    ap.add_argument("--first", action="store_true")
    run(**vars(ap.parse_args()))
