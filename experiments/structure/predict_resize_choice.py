"""Choose a frozen pinned response before joining any per-edit checks."""

import argparse
from pathlib import Path

from direct_gather_mode import finish
from draw_port_stream import checked
from plan_conditional_links import private
from predict_stitch_program import digest, read, record_json
from screen_panel_edits import failures

from experiments.structure import evaluate_walk as base
from experiments.structure import predict_resize_parents as src
from experiments.structure import seam_envelope as alg
from sewable.gen.stitch_program import compact

STUDY = "predict_resize_choice"
SPEC = Path("docs/resize-choice.md")
OLDER = src.prev.PRED
PRIOR = "caad2fcf2a4ee28d3e368c982e3676317bf43ffad41598e26f0d001d186c5520"
READERS = ("emitted", "lookup")
OPTIONS = ("equal", *READERS)


def lengths(p):
    return [
        (float(p.edge(s.a).length()), float(p.edge(s.b).length())) for s in p.stitches
    ]


def archive(root):
    earlier = root / src.src.STUDY
    prior = root / src.STUDY
    a, b = src.src.bind(earlier, OLDER), src.src.bind(prior, PRIOR)

    def get(i, key, parents):
        r = checked(prior, b, i)
        if r["input"] != key:
            raise ValueError("Wrong parent")
        raw = r["parents"]["raw"]
        if "owner" not in raw:
            return raw["edits"]
        if raw["owner"] != "equal" or src.identity(*parents["equal"]) != src.identity(
            *parents["raw"]
        ):
            raise ValueError("Wrong cached panel")
        old = checked(earlier, a, i)
        if old["input"] != key:
            raise ValueError("Wrong duplicate")
        return old["attempts"]

    return get


def restore(q, pin, item, programs, m):
    vals = item["solutions"]
    s = vals[m]
    if "owner" in s:
        if compact(programs[m]) != compact(programs[s["owner"]]):
            raise ValueError("Wrong shared coordinates")
        s = vals[s["owner"]]
    p, cost, _ = src.prev.unpinned(q, pin, s)
    return p, cost, s


def decision(scores):
    return {k: alg.choose(scores["equal"], scores[k], k) for k in READERS}


def describe(q, pin, item, programs, bands):
    scores = {}
    cache = {}
    for m in OPTIONS:
        p, cost, s = restore(q, pin, item, programs, m)
        token = compact(s["vertices"])
        if token not in cache:
            risk = alg.score(bands, lengths(p))
            cut = int(bool(failures(p, {pin, *s["vertices"].keys()})))
            raw = {k: src.src.engine.excess(p, programs[k]) for k in OPTIONS}
            cache[token] = (
                {
                    "cert": int(not cut and not risk),
                    "risk": risk,
                    "motion": cost,
                    "cut": cut,
                    **{k: round(float(raw[k].sum()), 9) for k in READERS},
                },
                raw,
            )
        status, raw = cache[token]
        if sum(raw[m] > 0) != s["bad"]:
            raise ValueError("Changed solver status")
        scores[m] = {**status, "bad": s["bad"]}
    choices = decision(scores)
    for v in scores.values():
        v["risk"] = str(v["risk"])
    return {"scores": scores, "choices": choices}


def predict(p, ops, records):
    bands = [alg.envelope(*ab) for ab in lengths(p)]
    if alg.score(bands, lengths(p)):
        raise ValueError("Invalid envelope")
    rows = []
    for (meta, q), item in zip(src.src.attempts(p), records, strict=True):
        if any(meta[k] != item[k] for k in meta):
            raise ValueError("Wrong intervention")
        if q is None:
            row = {
                "scores": {},
                "choices": {
                    k: {m: int(m == "reader") for m in alg.RULES} for k in READERS
                },
            }
        else:
            row = describe(q, meta["panel"], item, ops, bands)
        rows.append({**meta, **row})
    return rows


def run(root, validation, draw, published):
    private(root)
    mask = src.membership(root)
    idx, inputs = src.inputs(validation, draw)
    get = archive(root)
    out = root / STUDY
    out.mkdir(exist_ok=True)
    stamp = {
        "code": digest(Path(__file__)),
        "spec": digest(SPEC),
        "source": digest(Path(src.__file__)),
        "engine": digest(Path(alg.__file__)),
        "prior": PRIOR,
        "older": OLDER,
        "pool": src.POOL,
        "helpers": [
            digest(Path(x.__file__)) for x in (src.src, src.prev, src.src.engine)
        ],
    }
    if not published:
        record_json(out / "protocol.json", stamp)
    if read(out / "protocol.json") != stamp:
        raise ValueError("Protocol changed")
    pilot = [i for i, v in mask.items() if "raw" in v][:8]
    for part, ids in (("first", pilot), ("all", range(1, 501))):
        if published:
            base.check(out, part)
        if part == "all":
            base.check(out, "first")
        files = {}
        count = 0
        for i in ids:
            f = out / f"case_{i:03d}.json"
            data = []
            if "raw" in mask[i]:
                par = inputs(i, [k for k in mask[i] if k in ("equal", "raw")])
                data = predict(*par["raw"], get(i, idx[f.name], par))
            obj = {
                "rank": i,
                "source": digest(out / "protocol.json"),
                "input": idx[f.name],
                "edits": data,
            }
            if not published and (part == "first" or i not in pilot):
                record_json(f, obj)
            if read(f) != obj:
                raise ValueError("Different prediction")
            files[f.name] = digest(f)
            count += len(data)
            if i % 100 == 0:
                print(i, flush=True)
        if part == "all" and count != 888:
            raise ValueError("Wrong count")
        if not published:
            finish(out, part, files)
        base.check(out, part)
        print(part, count, digest(out / part / "done.json"), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "validation", "draw"):
        p.add_argument(name, type=Path)
    p.add_argument("--published", action="store_true")
    run(**vars(p.parse_args()))
