"""Ablate the equality guard and cross original readers at shared roles on raw parents."""

import argparse
from pathlib import Path

from direct_gather_mode import finish
from draw_port_stream import checked
from plan_conditional_links import private
from predict_stitch_program import digest, read, record_json

from experiments.structure import evaluate_walk as base
from experiments.structure import predict_resize_parents as src
from sewable.gen.stitch_program import compact

SPEC = Path("docs/resize-guard.md")
STUDY = "predict_resize_guard"
PRED = "caad2fcf2a4ee28d3e368c982e3676317bf43ffad41598e26f0d001d186c5520"
NEW = ("strict", "plain", "numbers", "roles")


def role(op):
    return (op[0], None if op[0] == "seam_equal" else tuple(op[1]))


def variants(ops):
    variants = {k: [] for k in NEW}
    for m, e, t, a in zip(
        ops["ratio"], ops["emitted"], ops["lookup"], ops["equal"], strict=True
    ):
        if e[1] != 3 or t[1] != 3:
            raise ValueError("Unexpected fallback")
        same = role(e[0]) == role(t[0])
        variants["numbers"].append(e if same else t)
        variants["roles"].append(t if same else e)
        variants["strict"].append((["seam_equal", *sorted(m[0][1:3])], 3.0))
        variants["plain"].append(a if e[0][0] == "ease" else e)
    return variants


def predict(q, ops):
    known = {compact(v): k for k, v in ops.items()}
    active = {}
    owners = {}
    for k, x in variants(ops).items():
        token = compact(x)
        if token in known:
            owners[k] = known[token]
        else:
            active[k] = x
    return {"owners": owners, "edits": src.src.predict(q, active) if active else []}


def run(root, validation, draw, published):
    private(root)
    pool = src.membership(root)
    idx, parents = src.inputs(validation, draw)
    earlier = root / src.STUDY
    ff = src.src.bind(earlier, PRED)
    out = root / STUDY
    out.mkdir(exist_ok=True)
    stamp = {
        "code": digest(Path(__file__)),
        "spec": digest(SPEC),
        "source": digest(Path(src.__file__)),
        "engine": digest(Path(src.src.engine.__file__)),
        "prior": PRED,
    }
    if not published:
        record_json(out / "protocol.json", stamp)
    if read(out / "protocol.json") != stamp:
        raise ValueError("Protocol changed")
    pilot = [i for i, v in pool.items() if "raw" in v][:8]
    for part, ids in (("first", pilot), ("all", range(1, 501))):
        if published:
            base.check(out, part)
        if part == "all":
            base.check(out, "first")
        files = {}
        for i in ids:
            f = out / f"case_{i:03d}.json"
            old = checked(earlier, ff, i)
            if old["input"] != idx[f.name] or set(old["parents"]) != set(pool[i]):
                raise ValueError("Different pool")
            data = predict(*parents(i, ["raw"])["raw"]) if "raw" in pool[i] else None
            obj = {
                "rank": i,
                "source": digest(out / "protocol.json"),
                "input": idx[f.name],
                "variants": data,
            }
            if not published and (part == "first" or i not in pilot):
                record_json(f, obj)
            if read(f) != obj:
                raise ValueError("Different prediction")
            files[f.name] = digest(f)
            if i % 100 == 0:
                print(i, flush=True)
        if not published:
            finish(out, part, files)
        base.check(out, part)
        print(part, digest(out / part / "done.json"), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "validation", "draw"):
        p.add_argument(name, type=Path)
    p.add_argument("--published", action="store_true")
    run(**vars(p.parse_args()))
