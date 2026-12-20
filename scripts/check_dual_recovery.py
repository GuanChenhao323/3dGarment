"""Count distinct designs behind rescues and reconcile verification changes."""

import argparse
import json
from collections import Counter
from pathlib import Path

from compare_vertex_transfer import inputs
from draw_port_stream import checked
from predict_stitch_program import digest


def check(root):
    files = []
    for folder, script, h in [
        (
            "dual_request",
            "project_dual_requests",
            "de4fea5673103d8dd7495bffe372c4619bc1ba404772594cd8ff6a7d8c7b399a",
        ),
        (
            "check_losses",
            "audit_check_losses",
            "38bb3c4213d2285de3febe6e31c8686bf3a6d8c5a6ddcd4d221038d38bb500d5",
        ),
    ]:
        src = root / folder
        if digest(src / "all/done.json") != h:
            raise ValueError("Changed archive")
        files.append((src, inputs(src, "all", script)[1]))
    cnt = Counter()
    designs = Counter()
    groups = set()
    for i in range(1, 501):
        r, t = [checked(src, idx, i) for src, idx in files]
        if r["input"][:2] != t["input"]:
            raise ValueError("Wrong drawings")
        for s, v in r["runs"].items():
            a, b, z = [v[k]["verified"] for k in ("original", "mode", "dual")]
            loss = t["runs"][s]
            if bool(b and not a) != bool(loss and loss["change"] == "loss"):
                raise ValueError("Wrong contrast")
            if z < a or z > a and not b:
                raise ValueError("Not a pure rescue")
            if b and not a:
                why = tuple(sorted({x[0] for x in loss["errors"]}))
                cnt[why, r["saved"][s]["dual"]["status"], z] += 1
                if z:
                    designs[i] += 1
                    groups.add(json.dumps(r["group"], sort_keys=True))
    print(
        "rescued groups, designs, multiplicities:",
        len(groups),
        len(designs),
        sorted(designs.values()),
    )
    print(sorted(cnt.items()))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    check(**vars(p.parse_args()))
