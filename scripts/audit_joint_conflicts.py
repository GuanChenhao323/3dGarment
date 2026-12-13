"""Separate local incompatibility from coupling on the frozen Receiver drawings."""

import argparse
import json
from pathlib import Path

from audit_allocation_capacity import present, radius
from compare_vertex_transfer import inputs
from compare_visible_repairs import pair
from direct_gather_mode import finish
from draw_port_stream import checked
from local_request_conflict import conflict_type, local_fit
from minimum_seam_radius import individual
from predict_stitch_program import digest, record_json
from score_stitch_program import parse_output
from seam_fragments import signature

from sewable.gen.stitch_program import compact

TYPES = ("amount", "direction", "missed", "extra", "other")


def inspect(b, c, s, d, g):
    old = g["counts"]["receiver"]
    z = {k: old[k] for k in ("eligible", "possible", "own_possible", "joint_possible")}
    z.update(
        dict.fromkeys(
            (
                "conflicting",
                "coupled_only",
                "has_local",
                "amount_only",
                "role_only",
                "mixed",
                "need_more",
                "withdraw_amount",
                "withdraw_role",
                "withdraw_local",
                "one_value",
                "many_values",
                "single",
                "multiple",
            ),
            0,
        )
    )
    for k in TYPES:
        z[k] = z["has_" + k] = 0
    if not (old["possible"] and old["own_possible"] and not old["joint_possible"]):
        return z, {}
    z["conflicting"] = 1
    block = s["paths"]["plain"]
    entries = {
        "orthogonal": block["entries"][block["owners"]["separate"]],
        **d["entries"],
    }
    obj = entries[d["owners"]["receiver"]]["drawing"]["geometry"]
    p = parse_output(compact(obj), "geometry")[0]
    predicted = c["entries"][c["owners"]["separate"]]["ops"]
    truth = b["proof"]["free"]["initial"]["ops"]
    labels = {pair(*o[1:3]): o for o in truth}
    if not len(labels) == len(predicted) == len(p.stitches):
        raise ValueError("Incomplete")
    witnesses = {}
    amounts = set()
    for j, y in enumerate(predicted):
        key = pair(*y[1:3])
        x = labels[key]
        if x[0] == y[0] == "seam_equal":
            continue
        box = [individual(p.edge(a), 10.0)[1] for a in key]
        if local_fit(key, box, [x, y]):
            continue
        if not all(local_fit(key, box, [o]) for o in (x, y)):
            raise ValueError("Individual failure")
        k = conflict_type(x, y)
        z[k] += 1
        z["has_" + k] = 1
        witnesses[j] = k
        if k == "amount":
            amounts.add(round(x[3], 6))
    z["one_value"] = int(len(amounts) == 1)
    z["many_values"] = int(len(amounts) > 1)
    z["single"] = int(len(witnesses) == 1)
    z["multiple"] = int(len(witnesses) > 1)
    has_amount = "amount" in witnesses.values()
    role = bool(set(witnesses.values()) - {"amount"})
    z.update(
        coupled_only=int(not witnesses),
        has_local=int(bool(witnesses)),
        amount_only=int(has_amount and not role),
        role_only=int(role and not has_amount),
        mixed=int(has_amount and role),
    )
    results = {}
    for name, types in (("amount", TYPES[:1]), ("role", TYPES[1:]), ("local", TYPES)):
        rest = [o for j, o in enumerate(predicted) if witnesses.get(j) not in types]
        r = radius(p, truth + rest)
        results[name] = r
        z["withdraw_" + name] = int(present(r))
    z["need_more"] = int(bool(witnesses) and not z["withdraw_local"])
    return z, {
        "withdrawal_radii": results,
        "witnesses": [[i, k] for i, k in witnesses.items()],
    }


def run(base, common, source, draw, capacity, out, first):
    roots = (base, common, source, draw, capacity)
    names = (
        "grade_panel_vectors",
        "project_common_start",
        "draw_signed_feed",
        "draw_allocations",
        "audit_allocation_capacity",
    )
    meta, locks = zip(
        *(inputs(p, "all", k) for p, k in zip(roots, names, strict=True)), strict=True
    )
    hashes = [digest(p / "all/done.json") for p in roots]
    ix = (1, 3, 2, 5)
    if (
        not out.resolve().is_relative_to(Path.home().resolve())
        or [meta[-1]["inputs"][j] for j in ix] != hashes[:4]
    ):
        raise ValueError("Different source")
    out.mkdir(exist_ok=True, parents=True)
    record_json(
        out / "protocol.json",
        {
            "code": digest(Path(__file__)),
            "helpers": {
                **meta[-1]["helpers"],
                **signature((*names, "local_request_conflict")),
            },
            "inputs": hashes,
        },
    )
    stamp = digest(out / "protocol.json")
    files = {}
    rows = []
    for i in range(1, 9 if first else 501):
        f = f"case_{i:03d}.json"
        values = [checked(p, h, i) for p, h in zip(roots, locks, strict=True)]
        hh = [k[f] for k in locks]
        if [values[-1]["input"][j] for j in ix] != hh[:4]:
            raise ValueError("Wrong case")
        z, proof = inspect(*values)
        record_json(
            out / f,
            json.loads(
                compact(
                    {
                        "rank": i,
                        "source": stamp,
                        "input": hh,
                        "counts": z,
                        "proof": proof,
                    }
                )
            ),
        )
        files[f] = digest(out / f)
        rows.append(z)
    table = [
        {
            "support": "total",
            "n": len(rows),
            **{k: sum(v[k] for v in rows) for k in rows[0]},
        }
    ]
    finish(out, "first" if first else "all", files, {"conflicts.csv": table})


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    for name in ("base", "common", "source", "draw", "capacity", "out"):
        ap.add_argument(name, type=Path)
    ap.add_argument("--first", action="store_true")
    run(**vars(ap.parse_args()))
