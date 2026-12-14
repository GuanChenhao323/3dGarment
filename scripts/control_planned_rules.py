"""Apply training lookup and modal-amount controls to frozen image-only proposals."""

import argparse
import json
from pathlib import Path

from action_lookup import predict
from compare_vertex_transfer import inputs
from direct_gather_mode import finish
from draw_port_stream import checked
from predict_receiver import solve
from predict_stitch_program import digest, record_json
from project_action_lookup import training
from seam_fragments import signature

from sewable.gen.stitch_program import compact

CONTROLS = ("lookup", "modal")


def modal(codes):
    return [["gather", x[1], 1.1] if x and x[0] == "gather" else x for x in codes]


def controls(tokens, entry, tables):
    d = entry["drawing"]
    if d["status"] != "ok":
        return {"status": d["status"]}
    _, links, programs, count, hits = predict(tokens, tables)
    if compact(links) != compact(d["geometry"]["stitches"]):
        raise ValueError("Different stitch order")
    prior = entry["codes"]
    rules = {"lookup": programs["backoff"], "modal": modal(prior["predicted"])}
    if not all(len(v) == len(links) for v in (*prior.values(), *rules.values())):
        raise ValueError("Invalid rule count")
    owners = {compact(v): k for k, v in prior.items()}
    names = {k: owners.setdefault(compact(v), k) for k, v in rules.items()}
    fresh = {k: v for k, v in rules.items() if names[k] == k}
    steps = solve(d, fresh) if fresh else {}
    return {
        "status": "ok",
        "support": count,
        "hits": hits,
        "codes": rules,
        "owners": names,
        "solutions": steps,
    }


def run(data, decoded, draw, out, first):
    dm, df = inputs(decoded, "all", "decode_planned_stitches")
    xm, xf = inputs(draw, "all", "draw_planned_stitches")
    if not (
        out.resolve().is_relative_to(Path.home().resolve())
        and not dm["small"]
        and not xm["small"]
        and xm["decoded"] == digest(decoded / "protocol.json")
    ):
        raise ValueError("Wrong source")
    out.mkdir(exist_ok=True, parents=True)
    tables = training(data, dm["paired"])
    record_json(
        out / "protocol.json",
        {
            "code": digest(Path(__file__)),
            "helpers": signature(
                (
                    "action_lookup",
                    "project_action_lookup",
                    "panel_interfaces",
                    "predict_receiver",
                    "free_pair_readout",
                    "run_free_boundary",
                    "draw_port_stream",
                    "anonymous_pattern",
                )
            ),
            "training": digest(data / "protocol.json"),
            "decoded": digest(decoded / "all/done.json"),
            "draw": digest(draw / "all/done.json"),
        },
    )
    stamp = digest(out / "protocol.json")
    pilot = None if first else inputs(out, "first", "control_planned_rules")[1]
    files = {}
    for i in range(113, 121 if first else 501):
        name = f"case_{i:03d}.json"
        if pilot and i <= 120:
            r = checked(out, pilot, i)
            if r["input"] != xf[name]:
                raise ValueError("Pilot changed")
        else:
            d = checked(decoded, df, i)
            x = checked(draw, xf, i)
            if x["input"] != df[name] or set(x["owners"].values()) != set(x["entries"]):
                raise ValueError("Wrong drawing")
            z = {
                a: controls(d["greedy"][a]["actions"], v, tables)
                for a, v in x["entries"].items()
            }
            record_json(
                out / name,
                json.loads(
                    compact(
                        {"rank": i, "source": stamp, "input": xf[name], "entries": z}
                    )
                ),
            )
        files[name] = digest(out / name)
        if i % 40 == 0:
            print(i, flush=True)
    finish(out, "first" if first else "all", files)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    for k in ("data", "decoded", "draw", "out"):
        ap.add_argument(k, type=Path)
    ap.add_argument("--first", action="store_true")
    run(**vars(ap.parse_args()))
