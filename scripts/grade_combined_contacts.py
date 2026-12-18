"""Score only genuinely new combined constructions and bind reused rows by digest."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from compare_vertex_transfer import inputs
from draw_port_stream import checked
from form_combined_contacts import SPEC
from grade_contact_contours import EXEC, FORM, LOCK, MODES, PRED, follow, verify_content
from grade_external_8b import drawings
from grade_stitch_addresses import assess
from paired_program_peers import archive
from predict_stitch_program import digest
from score_coupled_images import cohort
from score_stitch_program import matched_ops, parse_output, reference
from seam_fragments import signature
from summarize_contact_contours import GRADE

from sewable.eval.sewability import intent_transfer

COMBINED = "aba82ea1fbdb8741c27949156fd55a1a073822e86f9d005ce2cb686e346d7b33"


def one(task):
    i, paths, sig, ref = task
    name = f"case_{i:03d}.json"
    a, b, z, c = [
        checked(path, {name: h}, i) for path, h in zip(paths, sig, strict=True)
    ]
    if (
        c["input"] != [sig[0], b["input"][1], sig[1]]
        or z["input"][:2] != b["input"]
        or z["input"][3] != sig[1]
        or set(c["owners"]) != set(MODES)
    ):
        raise ValueError("Unpaired drawing")
    out = {
        "input": sig,
        "owners": c["owners"],
        "scores": {},
        "proofs": {},
        "motion": {},
        "audit": {},
    }
    keys = set(c["owners"].values())
    if keys - {"free"} != {
        *c["results"],
        *("prior_" + k for k in b["results"] if "prior_" + k in keys),
    }:
        raise ValueError("Missing owner")
    if not c["results"]:
        return out
    rec = a["hosts"]["program"]
    entry = rec["edits"][rec["choices"]["free"]]
    new = set(entry["new"])
    raw, mixed, _ = parse_output(entry["text"], "program")
    truth = reference(ref)
    frozen = matched_ops(intent_transfer(raw, *truth)[0])
    for m, x in c["results"].items():
        verify_content(entry["text"], x["text"], new)
        out["scores"][m], out["proofs"][m] = assess(
            x["text"], "program", x["draw"], truth
        )
        d = drawings(x["text"], "program", x["draw"])
        out["motion"][m] = x["motion"]
        out["audit"][m] = {
            k: follow(raw, d["raw"][1], d["emitted"][1], ops, new)
            for k, ops in (("mixed", mixed), ("transferred", frozen))
        }
    return out


def run(data, refs, root, first):
    src = [
        ("contact_swap", "plan_contact_swap", PRED),
        ("contact_contours", "form_contact_contours", FORM),
        ("contact_contours_grade", "grade_contact_contours", GRADE),
        ("combined_contacts", "form_combined_contacts", COMBINED),
    ]
    truth = cohort(data, refs)
    files = []
    helpers = {}
    paths = []
    for k, code, h in src:
        path = root / k
        paths.append(path)
        meta, f = inputs(path, "all", code)
        if (
            digest(path / "all/done.json") != h
            or (
                h == GRADE
                and (
                    meta["refs"] != digest(refs)
                    or meta["sources"] != [PRED, EXEC, LOCK, FORM]
                )
            )
            or (h == COMBINED and meta["plan"] != digest(SPEC))
        ):
            raise ValueError("Different study")
        files.append(f)
        helpers.update(meta["helpers"])
    stamp = {
        "code": digest(Path(__file__)),
        "code_name": Path(__file__).name,
        "plan": digest(SPEC),
        "refs": digest(refs),
        "sources": [h for _, _, h in src],
        "helpers": {
            **helpers,
            **signature(tuple(c for _, c, _ in src) + ("summarize_contact_contours",)),
        },
    }
    tasks = []
    for i, ref in enumerate(truth[: 8 if first else 500], 1):
        name = f"case_{i:03d}.json"
        tasks.append((i, paths, [f[name] for f in files], ref))
    with ProcessPoolExecutor(max_workers=2) as pool:
        stream = pool.map(one, tasks)

        def evaluate(i, name):
            out = next(stream)
            if out["input"] != [f[name] for f in files]:
                raise ValueError("Wrong order")
            return out

        rows = archive(root / "combined_grade", stamp, first, evaluate)
    print(len(rows), "inputs", sum(len(r["scores"]) for r in rows), "new scores")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    for k in ("data", "refs", "root"):
        ap.add_argument(k, type=Path)
    ap.add_argument("--first", action="store_true")
    run(**vars(ap.parse_args()))
