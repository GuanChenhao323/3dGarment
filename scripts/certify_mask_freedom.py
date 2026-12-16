"""Independent group-option MILP audit of forced named pairings at supplied masks."""

import argparse
import json
import warnings
from pathlib import Path

import numpy as np
import torch
from audit_conditional_masks import ARMS, LEVELS, assess, tables
from audit_stitch_novelty import records
from boundary_bundles import compile_actions, encode, load
from compare_vertex_transfer import inputs
from direct_gather_mode import finish
from draw_port_stream import checked
from plan_conditional_links import PILOT, private
from predict_stitch_program import digest, record_json
from propose_bundle_graphs import FIT
from scipy.optimize import Bounds, LinearConstraint, milp
from scipy.sparse import csc_matrix
from score_coupled_images import cohort
from seam_fragments import signature
from stitch_topology import structure
from train_pair_readout import backbone

from sewable.gen.train import target_of


def code(option, k):
    if k == "counts":
        return len(option)
    if k == "partners":
        return tuple((x, y) for x, y, f in option)
    if k == "signed":
        return tuple((x, y, f & 1) for x, y, f in option)
    if k == "full":
        return tuple(map(tuple, option))
    raise ValueError("Unknown projection")


def solve(mat, cost):
    with warnings.catch_warnings():
        warnings.filterwarnings(
            "ignore", message="Unrecognized options detected.*threads.*"
        )
        result = milp(
            cost,
            integrality=1,
            bounds=Bounds(0, 1),
            constraints=LinearConstraint(mat, 1, 1),
            options={"threads": 1, "mip_rel_gap": 0.0, "node_limit": 10000},
        )
    if result.status == 2:
        return None
    if not result.success:
        raise ValueError(result.message)
    vector = np.rint(result.x)
    if (
        not np.all(mat @ vector == 1)
        or abs(vector @ cost - result.fun) > 1e-6
        or not np.isin(vector, (0, 1)).all()
    ):
        raise ValueError("Invalid certificate")
    return np.flatnonzero(vector)


def certify(slots, keys, vocab, logits):
    # Every surviving pair group has its own row, including a skip column.
    if not set(slots) <= set(keys):
        return {"status": "unsupported"}
    ports = {(a, i) for (a,), v in slots.items() for i, t in enumerate(v) if t}
    index = {p: j for j, p in enumerate(sorted(ports))}
    pos = 0
    groups = 0
    columns = []
    nz = []
    for g, (k, opts) in enumerate(zip(keys, vocab, strict=True)):
        if len(k) == 1:
            if k in slots and slots[k] not in map(tuple, opts):
                return {"status": "unsupported"}
        else:
            choices = []
            for j, v in enumerate(opts[1:], 1):
                ends = [(k[0], x) for x, _, _ in v] + [(k[1], y) for _, y, _ in v]
                if len(set(ends)) != len(ends):
                    raise ValueError("Repeated edge")
                if ports.issuperset(ends):
                    choices.append((j, [index[p] for p in ends]))
            if choices:
                for j, occupied in [(0, []), *choices]:
                    nz.extend(
                        (i, len(columns)) for i in [len(ports) + groups, *occupied]
                    )
                    columns.append((g, opts[j], pos + j, pos))
                groups += 1
        pos += len(opts)
    if not groups:
        return {"status": "empty"}
    i, j = zip(*nz, strict=True)
    mat = csc_matrix(
        (np.ones(len(i)), (i, j)), shape=(len(ports) + groups, len(columns))
    )
    plans = {}
    reference = None
    for arm, s in zip(ARMS, logits, strict=True):
        cost = np.array([s[skip] - s[col] for _, _, col, skip in columns])
        ids = solve(mat, cost)
        if ids is None:
            if reference is not None:
                raise ValueError("Feasibility drift")
            return {"status": "empty"}
        selected = [columns[i][:2] for i in ids]
        if reference is None:
            reference = dict(selected)
        chosen = [(g, v) for g, v in selected if v]
        try:
            actions = compile_actions(slots | {keys[g]: v for g, v in chosen})
        except ValueError as err:
            plans[arm] = {"failure": str(err)}
        else:
            plans[arm] = {
                "chosen": chosen,
                "actions": actions,
                "score": float(-cost[ids].sum()),
            }
    forced = {}
    witnesses = {}
    for k in LEVELS:
        # Minimize how many groups retain the incumbent's projected decision.
        same = np.array(
            [float(code(v, k) == code(reference[g], k)) for g, v, _, _ in columns]
        )
        ids = solve(mat, same)
        if ids is None:
            raise ValueError("Inconsistent problem")
        forced[k] = bool(same[ids].sum() == groups)
        witnesses[k] = [(columns[j][0], columns[j][1]) for j in ids if columns[j][1]]
        compile_set = {keys[g]: v for g, v in witnesses[k]}
        claimed = [
            p
            for (a, b), opts in compile_set.items()
            for x, y, _ in opts
            for p in ((a, x), (b, y))
        ]
        if set(claimed) != ports or len(claimed) != len(ports):
            raise ValueError("Invalid witness")
    return {"status": "ok", "unique": forced, "plans": plans, "witnesses": witnesses}


@torch.no_grad()
def run(features, data, serial, plain, archive, paired, refs, root, first):
    private(root)
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    _, x, cfg = backbone(features, data, serial, plain, "val")
    fit = archive / "fit"
    old = root / "freedom"
    m, f = inputs(old, "all", "audit_conditional_masks")
    if not (
        m["fit"] == FIT == digest(fit / "all/done.json")
        and cfg["paired"] == m["paired"] == digest(paired / "paired.json")
        and m["refs"] == digest(refs)
    ):
        raise ValueError("Mixed sources")
    net, keys, vocab = load(fit, data, plain, cfg, x)
    logits = torch.cat([net.net(x[:112]), net.net(x[112:])]).numpy().astype(float)
    items = list(records(paired / "geometry.val.jsonl"))
    truth = cohort(paired, refs)
    out = root / "certificate"
    out.mkdir(exist_ok=True)
    record_json(
        out / "protocol.json",
        {
            "code": digest(Path(__file__)),
            "helpers": {**m["helpers"], **signature(("audit_conditional_masks",))},
            "archive": digest(old / "all/done.json"),
            "fit": FIT,
        },
    )
    h = digest(out / "protocol.json")
    rows = []
    saved = {}
    pilot = None if first else inputs(out, "first", "certify_mask_freedom")[1]
    for i in PILOT if first else range(1, 501):
        name = f"case_{i:03d}.json"
        prev = checked(old, f, i)
        assigned = encode(json.loads(target_of(items[i - 1])))
        if items[i - 1]["garment_id"] != truth[i - 1]["garment_id"]:
            raise ValueError("Wrong image")
        slots = {k: v for k, v in assigned.items() if len(k) == 1}
        z = certify(slots, keys, vocab, logits[[i - 1, (i - 1 + 250) % 500]])
        target = structure(json.loads(truth[i - 1]["geometry_text"]))
        actual = assess(
            z, {k: v for k, v in assigned.items() if len(k) == 2}, target, keys
        )
        prior = prev["audit"]
        if prior["status"] != "limited":
            if prior["status"] != z["status"] or prior.get("unique") != z.get("unique"):
                raise ValueError("Conflicting support certificate")
            if z["status"] == "ok":
                for a in ARMS:
                    u = prior["plans"][a]
                    w = z["plans"][a]
                    if abs(u["score"] - w["score"]) > 1e-5:
                        raise ValueError("Different maximum")
            if actual != prev["results"]:
                raise ValueError("Check tied optima")
        row = json.loads(
            json.dumps(
                {
                    "rank": i,
                    "source": h,
                    "input": f[name],
                    "tags": prev["tags"],
                    "audit": z,
                    "results": actual,
                    "limited": int(prior["status"] == "limited"),
                },
                allow_nan=False,
            )
        )
        if pilot and i in PILOT and checked(out, pilot, i) != row:
            raise ValueError("Pilot changed")
        record_json(out / name, row)
        rows.append(row)
        saved[name] = digest(out / name)
        if i % 50 == 0:
            print("certificate", i, flush=True)
    finish(out, "first" if first else "all", saved, tables(rows))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in (
        "features",
        "data",
        "serial",
        "plain",
        "archive",
        "paired",
        "refs",
        "root",
    ):
        p.add_argument(k, type=Path)
    p.add_argument("--first", action="store_true")
    run(**vars(p.parse_args()))
