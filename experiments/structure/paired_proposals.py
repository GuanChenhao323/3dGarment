"""Select an intact drawing from two generators with no reference correspondence."""

import argparse
from pathlib import Path

import paired8_transfer as base
from free_boundary_lengths import restore
from guard_cut_geometry import failures
from predict_stitch_program import digest, read

from experiments.structure import incident_free as free
from sewable.gen.stitch_program import compact, expand

SPEC = Path("docs/paired-proposals.md")
STUDY = "paired_proposals"
ARCH = {
    "draw_height_programs": "b78431e620a1f460d239ab21b70d7a18a8ac986b700f94e964c993071b839fd9",
    "draw_supervision": "5853bf71da026cf0c9c16abec02e65ed7e218824ba771d5d9b87906e4db5384b",
}
PAIRS = {"learned": ("height", "program"), "direct": ("direct", "geometry")}
POLICIES = ("raw", "equal", "lookup", "predicted")


def methods(pair):
    return POLICIES if pair == "learned" else POLICIES[:-1]


def decide(a, b):
    # Prefer a when the checks tie unless a was rejected and b was parsed.
    if a is None:
        return int(b is not None)
    return int(not a["pass"] and b is not None and b["pass"])


def evidence(p, q, ops):
    if base.displacement(p, q) > 10.00001:
        raise ValueError("Outside budget")
    bad = sum(base.residual(q, o) > 3 for o in ops or ())
    cut = int(bool(failures(q)))
    own = int(bool(ops) and not bad)
    return {
        "bad": bad,
        "own": own,
        "cut": cut,
        "pass": int(not cut and (ops is None or own)),
    }


def spatial(draw, arm, policies):
    draft = draw["entries"][draw["owners"][arm]]
    if draft["drawing"]["status"] != "ok":
        raise ValueError("Expected a valid spatial proposal")
    obj = draft["drawing"]["geometry"]
    p = base.parse_output(compact(obj), "geometry")[0]
    out = {"raw": evidence(p, p, None)}
    for k in policies[1:]:
        key = {
            "equal": "equal",
            "lookup": arm + "_mode",
            "predicted": arm + "_predicted",
        }[k]
        sol = draft["solutions"][key]
        if sol["status"] != "ok":
            raise ValueError("Expected a solved spatial proposal")
        out[k] = evidence(
            p, restore(p, **sol["step"]), expand(obj, draft["rules"][key])
        )
    return out


def autoregressive(item, text, arm, policies):
    if "invalid" in item:
        return dict.fromkeys(policies)
    p = base.parse_output(text, arm)[0]
    out = {}
    for k in policies:
        method = {"lookup": "procedure", "predicted": "emitted"}.get(k, k)
        q, ops = base.reconstruct(p, item["variants"], method)
        out[k] = evidence(p, q, ops)
    return out


def routes(a, b):
    return {
        k: {"spatial": decide(a[k], b[k]), "auto": 1 - decide(b[k], a[k])} for k in a
    }


def run(root, paired, val, adr, full, published):
    q = val.parent / "paired"
    cases, texts, seal = free.answers(q, val, False)
    path = adr / "inputs/generated"
    data = digest(paired / "paired.json")
    images = digest(paired / "geometry.val.jsonl")
    if (
        seal != free.DEVELOPMENT
        or digest(path / "all/done.json") != free.DRAW
        or images != digest(q / "geometry.val.jsonl")
        or any(read(root / k / "protocol.json")["paired"] != data for k in ARCH)
    ):
        raise ValueError("Different development data")
    _, idx = free.inputs(path, "all", "project_stitch_addresses")
    tag = {
        "archives": ARCH,
        "code": digest(Path(__file__)),
        "spec": digest(SPEC),
        "paired": data,
        "images": images,
        "draw8": free.DRAW,
        "seal": seal,
        "helpers": base.signature(
            (
                "paired8_transfer",
                "guard_cut_geometry",
                "free_boundary_lengths",
                "solve_local_seam_graph",
                "project_stitch_addresses",
            )
        ),
    }

    def process(i, items, sig):
        raw = free.checked(path, idx, i)
        if (
            raw["design"] != cases[i - 1]["design_id"]
            or items[1]["input"]["draw_height_programs"] != sig["draw_height_programs"]
        ):
            raise ValueError("Image pairing changed")
        result = {}
        for (label, (s, a)), plan in zip(PAIRS.items(), items, strict=True):
            keys = methods(label)
            x = spatial(plan, s, keys)
            y = autoregressive(raw["drawings"][a], texts[a][i - 1], a, keys)
            result[label] = {"spatial": x, "auto": y, "routes": routes(x, y)}
        return {"decisions": result, "input8": idx[f"case_{i:03d}.json"]}

    free.store.stage(root, STUDY, tag, full, published, process)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "paired", "val", "adr"):
        cli.add_argument(name, type=Path)
    for flag in ("--full", "--published"):
        cli.add_argument(flag, action="store_true")
    run(**vars(cli.parse_args()))
