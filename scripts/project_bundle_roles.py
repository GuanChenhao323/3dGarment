"""Project new blind requests once per distinct instruction sequence on joint drawings."""

import argparse
from pathlib import Path

from compare_vertex_transfer import inputs
from direct_gather_mode import finish
from draw_port_stream import checked
from predict_receiver import solve
from predict_stitch_program import digest, record_json
from seam_fragments import signature

from sewable.gen.stitch_program import compact


def project(e, r):
    d = e["drawing"]
    if d["status"] != "ok":
        if r["codes"] or r["owners"]:
            raise ValueError("Rejected case has instructions")
        return {}
    if (
        set(r["codes"]) != {"anonymous", "bundle"}
        or r["owners"].keys() != r["codes"].keys()
    ):
        raise ValueError("Missing alternatives")
    codes = {**e["codes"], **r["codes"]}
    fresh = {}
    for k in ("anonymous", "bundle"):
        o = r["owners"][k]
        if compact(codes[o]) != compact(codes[k]):
            raise ValueError("Wrong cached request")
        if o == k:
            fresh[k] = codes[k]
        elif o not in fresh and o not in e["solutions"]:
            raise ValueError("Cyclic alias")
    return solve(d, fresh) if fresh else {}


def run(draw, roles, out, first):
    part = "first" if first else "all"
    _, df = inputs(draw, "all", "draw_boundary_bundles")
    rm, rf = inputs(roles, "all", "read_bundle_roles")
    if not (
        out.resolve().is_relative_to(Path.home().resolve())
        and rm["draw"] == digest(draw / "all/done.json")
    ):
        raise ValueError("Study drift")
    out.mkdir(parents=True, exist_ok=True)
    record_json(
        out / "protocol.json",
        {
            "code": digest(Path(__file__)),
            "helpers": signature(
                (
                    "predict_receiver",
                    "draw_port_stream",
                    "run_free_boundary",
                    "free_pair_readout",
                    "solve_local_seam_graph",
                )
            ),
            "draw": rm["draw"],
            "roles": digest(roles / "all/done.json"),
        },
    )
    stamp = digest(out / "protocol.json")
    files = {}
    pilot = None if first else inputs(out, "first", "project_bundle_roles")[1]
    for i in range(113, 121 if first else 501):
        k = f"case_{i:03d}.json"
        d = checked(draw, df, i)
        r = checked(roles, rf, i)
        if r["draw"] != df[k]:
            raise ValueError("Unpaired draws")
        if pilot and i <= 120:
            row = checked(out, pilot, i)
            if row["roles"] != rf[k]:
                raise ValueError("Pilot drift")
        else:
            steps = project(d["entries"][d["owners"]["joint"]], r)
            row = {"rank": i, "source": stamp, "roles": rf[k], "steps": steps}
            record_json(out / k, row)
        files[k] = digest(out / k)
        if i % 25 == 0:
            print(i, flush=True)
    finish(out, part, files)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    for k in ["draw", "roles", "out"]:
        ap.add_argument(k, type=Path)
    ap.add_argument("--first", action="store_true")
    run(**vars(ap.parse_args()))
