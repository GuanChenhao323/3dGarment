"""Protect the identity of individual generated panels without reference geometry."""

import argparse
from pathlib import Path

from predict_stitch_program import digest

from experiments.structure import blind_panel_retention as near
from experiments.structure import incident_free as free
from experiments.structure import protect_raw as safe

proj = safe.proj
base = safe.base
SPEC = Path("docs/local-identity.md")
STUDY = "local_identity"
ARCH = {
    safe.STUDY: "04515125bb01a13b770fa83fb0240a65326d8df55cb4a025d915c520dfa52dcf",
    safe.parent.STUDY: safe.ARCHIVES[safe.parent.STUDY],
}


def alerts(p, z):
    c = near.cost(p, z)
    near.decide(c, True)
    return [
        name
        for name, d in zip(p.panels, c.diagonal() - c.min(1), strict=True)
        if d > near.EPS
    ]


def exclusions(cost, removed, names):
    rows = []
    for n in names:
        row = {k: int(k in removed) for k in cost if k[0] == n}
        if not row or all(row.values()):
            raise ValueError("Raw panel cannot be strictly closer to another")
        rows.append(row)
    return rows


def local(p, z, states, names):
    cost = proj.travel(p, z)
    bad = []
    for _, ops in states.values():
        keep = safe.losses(p, z, ops)[0]
        scopes = [
            {(n, int(i)) for r in o[1:3] for n, i in proj.vertices(p, r)} & cost.keys()
            for o in ops
        ]
        bad.extend(proj.limits(z, p, ops, scopes, keep))
    removed = set()
    for step in range(1, 33):
        bad.extend(exclusions(cost, removed, names))
        removed = proj.minimum(cost, bad)
        q = proj.restore(p, z, set(cost) - removed)
        names = alerts(p, q)
        if names:
            continue
        if any(safe.losses(p, q, ops)[1] for _, ops in states.values()):
            raise ValueError("Unprotected request")
        veto = proj.veto(q, p)
        return {
            "steps": step,
            "fallback": veto,
            "keep": [] if veto else sorted(set(cost) - removed),
        }
    return {"steps": 32, "fallback": "limit", "keep": []}


def original(p, states, arm, choice, prior):
    c = choice["methods"][arm]
    selected = c["least"] if c["trigger"] else prior["methods"][arm]
    return proj.restore(p, states[arm][0], {tuple(x) for x in selected["keep"]})


def choose(text, item, choice, prior):
    if "invalid" in item:
        if choice["methods"] or prior["methods"]:
            raise ValueError("Rejection changed")
        return None
    p = base.parse_output(text, "program")[0]
    states = {k: base.reconstruct(p, item["variants"], k) for k in safe.READERS}
    result = {}
    for k, (_, ops) in states.items():
        z = original(p, states, k, choice, prior)
        own = safe.losses(p, z, ops)[2]
        names = [] if own else alerts(p, z)
        out = {"alerts": names, "own": int(own)}
        if names:
            out.update(local(p, z, states, names))
        result[k] = out
    return result


def run(root, val, adr, full, published):
    path = adr / "inputs/generated"
    cases, texts, seal = free.answers(val.parent / "paired", val, False)
    if seal != free.DEVELOPMENT or digest(path / "all/done.json") != free.DRAW:
        raise ValueError("Unsealed drawing")
    _, idx = free.inputs(path, "all", "project_stitch_addresses")
    tag = {
        "archives": ARCH,
        "spec": digest(SPEC),
        "draw": free.DRAW,
        "answers": seal,
        "code": digest(Path(__file__)),
        "helpers": [
            digest(Path(m.__file__)) for m in (safe, proj, base, near, near.metrics)
        ],
    }

    def process(i, items, sig):
        raw = free.checked(path, idx, i)
        if (
            raw["design"] != cases[i - 1]["design_id"]
            or items[0]["input"][0] != sig[safe.parent.STUDY]
        ):
            raise ValueError("Different input")
        return {
            "decision": choose(
                texts["program"][i - 1], raw["drawings"]["program"], *items
            )
        }

    free.store.stage(root, STUDY, tag, full, published, process)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "val", "adr"):
        cli.add_argument(name, type=Path)
    for flag in ("--full", "--published"):
        cli.add_argument(flag, action="store_true")
    run(**vars(cli.parse_args()))
