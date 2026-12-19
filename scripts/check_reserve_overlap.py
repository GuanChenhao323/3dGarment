"""Post hoc paired overlaps between corrected programs and original failure stages."""

import argparse
import csv
import sys
from collections import Counter
from pathlib import Path

from compare_vertex_transfer import inputs
from draw_port_stream import checked
from predict_stitch_program import digest
from reserve_receiver_error import MODES, POLICIES

GRADE = "e2330b2109c4aa3dd7f7e332d64066a664ebcdc5c5b699e2249303af046a5efe"
TRACE = "44175b21f5cd85f2342d757d0a1d22b4b57c6dd5f025554587afb0647a2f8da2"


def read_rows(folder, expected, script):
    if digest(folder / "all/done.json") != expected:
        raise ValueError(f"Unexpected archive {folder.name}")
    _, index = inputs(folder, "all", script)
    return [checked(folder, index, i) for i in range(1, 501)]


def overlaps(scores, stages):
    def select(k, m, field):
        return {i for i, s in enumerate(scores) if s[k][m][field]}

    def gains(k, m, field):
        return select(k, m, field) - select(k, "original", field)

    for k in POLICIES:
        role, _, _ = k.partition("_")
        peer = ("procedure" if role == "emitted" else "emitted") + k[len(role) :]
        old = select(k, "original", "joint")
        new = select(k, "original", "full_rule") - select(role, "original", "full_rule")
        for m in MODES:
            (other,) = set(MODES) - {m}
            good = select(k, m, "joint")
            won = good - old
            v = select(k, m, "verified")
            reasons = Counter(stages[i][k]["stage"] for i in won)
            yield {
                "policy": k,
                "mode": m,
                "gained": len(won),
                "lost": len(old - good),
                "transfer": reasons["transfer"],
                "check": reasons["check"],
                "other": len(won) - reasons["transfer"] - reasons["check"],
                "new_rule_rescued": len(won & new),
                "new_rule_pass": len(good & new),
                "also_other_mode": len(won & gains(k, other, "joint")),
                "also_other_role": len(won & gains(peer, m, "joint")),
                "verified_gain": len(gains(k, m, "verified")),
                "verified_loss": len(select(k, "original", "verified") - v),
                "verified_gain_both_roles": len(
                    gains(k, m, "verified") & gains(peer, m, "verified")
                ),
                "joint_exclusive_role": len(good - select(peer, m, "joint")),
                "verified_exclusive_role": len(v - select(peer, m, "verified")),
                "eligible_missed": len(
                    (select(k, m, "full_rule") & select(k, m, "own")) - good
                ),
                "vs_raw_emitted_gain": len(
                    good - select("emitted", "original", "joint")
                ),
                "vs_raw_emitted_loss": len(
                    select("emitted", "original", "joint") - good
                ),
            }


def run(root):
    grade = read_rows(root / "reserve_grade", GRADE, "grade_receiver_reserve")
    trace = read_rows(root / "relay", TRACE, "audit_request_transfer")
    for r, a in zip(grade, trace, strict=True):
        if r["input"][:2] != a["input"][1:][::-1] or any(
            r["scores"][k]["original"] != a["scores"][k] for k in POLICIES
        ):
            raise ValueError("Different input or original grade")
    rows = list(overlaps([r["scores"] for r in grade], [a["runs"] for a in trace]))
    writer = csv.DictWriter(sys.stdout, fieldnames=list(rows[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    run(parser.parse_args().root)
