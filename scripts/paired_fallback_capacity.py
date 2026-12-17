"""Cross-tabulate 8B fallback failures against pre-existing capacity diagnoses."""

import argparse
from pathlib import Path

from audit_edge_capacity import STAGES
from check_plan_evidence import render
from compare_vertex_transfer import inputs
from draw_port_stream import checked
from paired_endpoint import DEVELOPMENT, locked
from plan_conditional_links import PILOT, private
from predict_stitch_program import digest
from seam_fragments import signature

AUDIT = "07b8839f594db228a67134294c4efa49a462f1654b69dae812f6e41ce51385b9"


def run(head, archive, validation, published):
    private(head)
    source = head / "paired_fallback"
    meta, idx = inputs(source, "all", "paired_fallback")
    audit = locked(archive / "all.json", AUDIT)
    old = locked(archive / "protocol.json", audit["protocol"])
    if (
        meta["validation"] != DEVELOPMENT
        or old["scores"] != locked(validation / "graded.json", DEVELOPMENT)["scores"]
        or old["helpers"] != signature(old["helpers"])
    ):
        raise ValueError("Different cohort")
    if digest(archive / "all/capacity.csv") != digest(
        Path("reports/paired8_generation_capacity.csv")
    ):
        raise ValueError("Changed inventory")

    def case(i):
        z = checked(source, idx, i)
        name = f"case_{i:03d}.json"
        a = locked(archive / name, audit["files"][name])
        if a["rank"] != i or a["protocol"] != audit["protocol"]:
            raise ValueError("Different image")
        result = {}
        for k, x in z["scores"].items():
            arm, method = k.split("_")
            base = a["arms"][arm]
            stage = base["stage"]
            if (
                stage not in STAGES
                or int(stage == "complete") != x["complete"]
                or int(stage == "rejected") != x["rejected"]
            ):
                raise ValueError("Inconsistent stage")
            if method != "procedure":
                prior = base["scores"]["predicted" if method == "emitted" else method]
                if any(x[t] != prior[t] for t in ("t2", "strict")):
                    raise ValueError("Different outcome")
            result[k] = (stage, x)
        return result

    pilot = {i: case(i) for i in PILOT}
    rows = []
    for i in range(1, 501):
        row = case(i)
        if i in pilot and row != pilot[i]:
            raise ValueError("Pilot drift")
        rows.append(row)
    output = []
    for k in sorted(rows[0]):
        for stage in STAGES:
            group = [r[k][1] for r in rows if r[k][0] == stage]
            output.append(
                {
                    "method": k,
                    "stage": stage,
                    "n": len(group),
                    **{
                        t: sum(x[t] for x in group)
                        for t in (
                            "t2",
                            "fallback_only",
                            "sensitivity",
                            "matched",
                            "both",
                        )
                    },
                }
            )
    data = render(output)
    if published:
        if data != Path("reports/paired_fallback_capacity.csv").read_bytes():
            raise ValueError("Table changed")
        print("Verified paired capacity")
    else:
        print(data.decode(), end="")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("head", "archive", "validation"):
        p.add_argument(k, type=Path)
    p.add_argument("--published", action="store_true")
    run(**vars(p.parse_args()))
