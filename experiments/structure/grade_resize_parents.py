"""Contrast identical resize requests by parent cohort without pooling repeated designs."""

import argparse
from pathlib import Path

from check_plan_evidence import render
from direct_gather_mode import finish
from draw_port_stream import checked
from plan_conditional_links import private
from predict_stitch_program import digest, read, record_json
from program_ease_edits import oracle
from screen_panel_edits import failures
from solve_local_seam_graph import residual

from experiments.structure import evaluate_walk as base
from experiments.structure import predict_resize_parents as src

prev = src.prev
orig = src.src
SPEC = src.SPEC
STUDY = "grade_resize_parents"
EARLY = "ccbbea062cc277b5578b1cb146c2090df09e0b6f3192f101d9847fb8ea0bf11a"


def raw_screen(parent, requests):
    truth = oracle(requests)
    out = []
    for meta, q in orig.attempts(parent):
        cut = int(q is not None and bool(failures(q, [meta["panel"]])))
        ok = int(q is not None and not cut and all(residual(q, x) <= 3 for x in truth))
        out.append({**meta, "cut": cut, "allowed": ok})
    return out


def same_screen(a, b):
    for x, y in zip(a, b, strict=True):
        if any(
            x[k] != y[k] for k in ("panel", "axis", "sign", "zero", "cut", "allowed")
        ):
            raise ValueError("Inconsistent parent approvals")


def assess(parents, raw, old, grade, earlier):
    if set(parents) != set(raw["parents"]) or set(parents) - {"raw"} != set(
        old["parents"]
    ):
        raise ValueError("Selection mismatch")
    out = {}
    screens = {}
    keys = {}
    for k, (q, programs) in parents.items():
        row = raw["parents"][k]
        keys[k] = src.identity(q, programs)
        screens[k] = (
            raw_screen(q, grade["requests"]) if k == "raw" else old["parents"][k]
        )
        owner = row.get("owner")
        if owner == "prior":
            if k != "equal":
                raise ValueError("Missing prior edit")
            data = earlier["outcomes"]
        elif owner is not None:
            if owner not in out or keys[owner] != keys[k]:
                raise ValueError("Invalid reused response")
            same_screen(screens[k], screens[owner])
            data = out[owner]["outcomes"]
        else:
            data = prev.grade(q, programs, grade["requests"], row["edits"], screens[k])
        if not data or len(data) != len(screens[k]):
            raise ValueError("Missing edit")
        fallback = {
            m: sum(t < 3 for op, t in programs[m])
            for m in ("equal", "emitted", "lookup")
        }
        out[k] = {
            "outcomes": data,
            "fallback": fallback,
            "seams": len(q.stitches),
            "owner": owner,
        }
    return out


def tables(rows):
    scores = []
    effects = []
    archive = []
    for sub in ("verified", "common"):
        for k in src.PARENTS:
            eligible = [
                r
                for r in rows
                if k in r["by_parent"]
                and (sub == "verified" or len(r["by_parent"]) == 4)
            ]
            z = [
                {"rank": r["rank"], "graph": r["graph"], **r["by_parent"][k]}
                for r in eligible
            ]
            tag = {"subset": sub, "parent": k}
            archive.append(
                {
                    **tag,
                    "parents": len(z),
                    "earlier": sum(a["owner"] == "prior" for a in z),
                    "reused": sum(a["owner"] in src.PARENTS for a in z),
                    "fresh": sum(a["owner"] is None for a in z),
                    "seams": sum(a["seams"] for a in z),
                    **{
                        m: sum(a["fallback"][m] for a in z)
                        for m in ("equal", "emitted", "lookup")
                    },
                }
            )
            reports = prev.tables(z)
            for r in reports["pinned_resize.csv"]:
                scores.append({**tag, **r, "inputs": len(rows)})
            for r in reports["pinned_resize_pairs.csv"]:
                effects.append({**tag, **r})
            if sub == "verified" and k == "equal":
                orig_scores = render(
                    [{**r, "inputs": len(rows)} for r in reports["pinned_resize.csv"]]
                )
                if (
                    orig_scores != Path("reports/pinned_resize.csv").read_bytes()
                    or render(reports["pinned_resize_pairs.csv"])
                    != Path("reports/pinned_resize_pairs.csv").read_bytes()
                ):
                    raise ValueError("S110 reproduction failed")
    return {
        "resize_parents.csv": scores,
        "resize_parents_pairs.csv": effects,
        "resize_parents_reuse.csv": archive,
    }


PRED = "caad2fcf2a4ee28d3e368c982e3676317bf43ffad41598e26f0d001d186c5520"


def run(root, validation, draw, peers, published):
    private(root)
    mask = src.membership(root)
    idx, parents = src.inputs(validation, draw)
    archives = []
    for d, h in (
        (root / src.STUDY, PRED),
        (peers / "ease_edits_v2", prev.SCREEN),
        (peers / "grade", orig.MASK),
        (root / prev.STUDY, EARLY),
    ):
        archives.append((d, orig.bind(d, h)))
    if read(root / src.STUDY / "protocol.json")["spec"] != digest(SPEC):
        raise ValueError("Changed protocol")
    out = root / STUDY
    out.mkdir(exist_ok=True)
    stamp = {
        "code": digest(Path(__file__)),
        "spec": digest(SPEC),
        "prediction": PRED,
        "screen": prev.SCREEN,
        "mask": orig.MASK,
        "earlier": EARLY,
        "evaluation": digest(Path(prev.__file__)),
        "src": digest(Path(src.__file__)),
    }
    if not published:
        record_json(out / "protocol.json", stamp)
    if read(out / "protocol.json") != stamp:
        raise ValueError("Protocol changed")
    pilot = [i for i, v in mask.items() if v][:8]
    for part, ids in (("first", pilot), ("all", range(1, 501))):
        if published:
            base.check(out, part)
        if part == "all":
            base.check(out, "first")
        files = {}
        rows = []
        for i in ids:
            f = out / f"case_{i:03d}.json"
            raw, old, grade, earlier = [checked(d, ff, i) for d, ff in archives]
            if (
                raw["input"] != idx[f.name]
                or raw["input"] != old["input"][0]
                or old["input"][2] != archives[2][1][f.name]
                or old["graph"] != grade["key"]
            ):
                raise ValueError("Changed inputs")
            by_parent = assess(parents(i, mask[i]), raw, old, grade, earlier)
            obj = {
                "rank": i,
                "source": digest(out / "protocol.json"),
                "graph": old["graph"],
                "by_parent": by_parent,
            }
            if not published and (part == "first" or i not in pilot):
                record_json(f, obj)
            if read(f) != obj:
                raise ValueError("Different result")
            files[f.name] = digest(f)
            rows.append(obj)
            if i % 100 == 0:
                print(i, flush=True)
        reports = tables(rows) if part == "all" else {}
        if not published:
            finish(out, part, files, reports)
        base.check(out, part)
        for name, t in reports.items():
            if render(t) != (out / part / name).read_bytes() or (
                published and render(t) != Path("reports", name).read_bytes()
            ):
                raise ValueError("Stale table")
        print(part, digest(out / part / "done.json"), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "validation", "draw", "peers"):
        p.add_argument(name, type=Path)
    p.add_argument("--published", action="store_true")
    run(**vars(p.parse_args()))
