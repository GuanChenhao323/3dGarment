"""Count missing or incorrect instructions in designs that passed the earlier geometry tests."""

import argparse
import csv
import sys
from collections import Counter, defaultdict
from pathlib import Path

from compare_vertex_transfer import inputs
from draw_port_stream import checked
from score_rule_recovery import MODELS


def audit(root):
    _, files = inputs(root, "all", "score_rule_recovery")
    stats = defaultdict(Counter)
    for i in range(1, 501):
        row = checked(root, files, i)
        for m in MODELS:
            arms = row["scores"]["own"][m]
            if not arms["all"]["verified"]:
                continue
            c = stats[m]
            c["verified"] += 1
            failures = []
            for k in ("seam_equal", "ease", "gather"):
                z = Counter(arms[k])
                if z["target"] != z["match"]:
                    raise ValueError("Missing correspondence")
                c[k + "_n"] += z["target"]
                c[k + "_bad"] += z["target"] - z["three"]
                if z["target"] != z["three"]:
                    failures.append(k)
            c["all_correct"] += int(not failures)
            c["ease_only"] += int(failures == ["ease"])
            c["others"] += int(bool(failures) and failures != ["ease"])
            if bool(arms["all"]["verified_rule"]) != (not failures):
                raise ValueError("Inconsistent design decision")
    return [{"method": m, **dict(stats[m])} for m in MODELS]


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    table = audit(**vars(p.parse_args()))
    w = csv.DictWriter(sys.stdout, fieldnames=list(table[0]), lineterminator="\n")
    w.writeheader()
    w.writerows(table)
