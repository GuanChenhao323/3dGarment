"""Pin one generated edge on verified parents and save every blind response."""

import argparse
from pathlib import Path

import locked_edge_response as edit
from compare_visible_repairs import pair
from score_stitch_program import parse_output

from experiments.structure import audit_novel_counts as old
from experiments.structure import draw_novel_counts as model
from experiments.structure import grade_soft_veto as prior
from experiments.structure.predict_ease_veto import attach
from sewable.gen.stitch_program import compact, expand

SPEC = Path("docs/verified-edits.md")
STUDY = "draw_verified_edits"
ARCHIVES = {
    prior.STUDY: "22b5521c688baea7ec0037eb983bd8228bf644e42f5241e5b814887c1ae3445e",
    **dict(list(prior.ARCHIVES.items())[:3]),
}
READERS = ("hold", "equal", "ratio", "bare", "attached")


def choose(s):
    if s["keep"]["signed_verified"]:
        return "keep"
    return "soft" if s["soft"]["signed_verified"] else "skip"


def parent(items, sig):
    grades, new, dec, base = items
    if grades["input"][:3] != sig[1:4]:
        raise ValueError("Parents changed")
    arm = choose(grades["scores"])
    if arm == "skip":
        return arm, None
    owner = new["owners"][arm]
    entry = (
        base["drawings"][base["owners"]["joint"]]["entries"]["separate"]
        if owner == "keep"
        else new["entries"][owner]
    )
    obj = entry["drawing"]["geometry"]
    p = parse_output(compact(obj), "geometry")[0]
    q = model.match.restore(p, **entry["solution"]["step"])
    bare = entry["rules"]
    codes = attach(bare, dec["interval"])
    return arm, (obj, q, expand(obj, bare), expand(obj, codes))


def trials(p, bare, attached):
    fixed = edit.freeze(p)
    rows = []
    for l, r in zip(bare, attached, strict=True):
        key = pair(*l[1:3])
        if key != pair(*r[1:3]):
            raise ValueError("Instruction moved")
        ops = {"bare": l, "attached": r}
        rows.append(
            {
                "pair": key,
                "ops": ops,
                "edits": [
                    edit.edit(p, fixed, a, b, d, ops)
                    for a, b in (key, key[::-1])
                    for d in edit.STEP
                ],
            }
        )
    if not rows or sorted(r["pair"] for r in rows) != sorted(
        pair(s.a, s.b) for s in p.stitches
    ):
        raise ValueError("Wrong trials")
    return rows


def evaluate(items, sig):
    arm, info = parent(items, sig)
    return {"arm": arm, "trials": trials(*info[1:]) if info else []}


def tables(rows):
    result = []
    for arm, n in (("skip", 386), ("keep", 111), ("soft", 3)):
        sub = [r for r in rows if r["arm"] == arm]
        tests = [z for r in sub for t in r["trials"] for z in t["edits"]]
        if len(sub) != n or any(len(t["edits"]) != 4 for r in sub for t in r["trials"]):
            raise ValueError("Changed population")
        result.append(
            {
                "arm": arm,
                "images": len(sub),
                "stitches": len(tests) // 4,
                "requests": len(tests),
                "pinned": sum(z["status"] == "hit" for z in tests),
            }
        )
    return {"verified_edit_inputs.csv": result}


def run(root, published):
    old.private(root)
    arc = [(root / k, old.bind(root / k, h)) for k, h in ARCHIVES.items()]
    out = root / STUDY
    stamp = {
        "code": old.digest(Path(__file__)),
        "spec": old.digest(SPEC),
        "archives": ARCHIVES,
        "editor": old.digest(Path(edit.__file__)),
    }
    if not published:
        out.mkdir(exist_ok=True)
        old.record_json(out / "protocol.json", stamp)
    if old.read(out / "protocol.json") != stamp:
        raise ValueError("Stale protocol")
    for part, n in (("first", 8), ("all", 500)):
        rows = []
        for i in range(1, n + 1):
            sig = [f[f"case_{i:03d}.json"] for _, f in arc]
            items = [old.checked(path, f, i) for path, f in arc]
            z = evaluate(items, sig)
            rows.append({"rank": i, "input": sig, **z})
            if i % 25 == 0:
                print(i, flush=True)
        model.save(out, part, rows, published, tables(rows) if n == 500 else None)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("--published", action="store_true")
    run(**vars(p.parse_args()))
