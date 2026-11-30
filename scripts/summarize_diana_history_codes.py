"""Compare construction marks with and without a source tape reading on four bodies."""
import argparse
import csv
import json
from pathlib import Path
import sys


def summarize(root):
    for tag in ("0.96-narrowArm","1.04-deepChest","1.015-wideArm","1.055-deepChest"):
        def read(label):
            return json.loads((root/f"history-{label}-{tag}.json").read_text())
        b=read("codebook")
        mix=read("code-blends")
        replay=read("code-replay")
        m=b["methods"]
        assert b["archive"]==mix["archive"]
        yield dict(body=tag,archive=b["archive"],histories=b["histories"],settings=len(m["joint"]["queries"]),
                   no_mark_robust=m["none"]["robust"],old_mark_robust=m["original"]["robust"],
                   binary_robust=m["binary"]["robust"],binary_worst_mm=b["binary_minimax_mm"],
                   tape_mod3_robust=m["tape_mod_3"]["robust"],native_alphabet=b["alphabet"],
                   joint_robust=m["joint"]["robust"],joint_worst_mm=m["joint"]["worst_radius"],
                   two_center_impossible_mm=" ".join(map(str,b["two_center_witnesses"])),
                   mark_reading_pairs=m["joint"]["calibrated_bins"],direct_states=b["direct"]["alphabet"],
                   direct_bits=b["direct"]["bits"],direct_worst_mm=b["direct"]["radius_mm"],
                   direct_swap1=replay["direct"]["totals"]["swap1"],
                   direct_swap2=replay["direct"]["totals"]["swap2"],
                   joint_swap1=replay["joint"]["totals"]["swap1"],joint_swap2=replay["joint"]["totals"]["swap2"],
                   blended_alphabet=mix["alphabet"],blended_worst_mm=mix["worst_mm"],blend_queries=mix["blended_queries"])


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    rows=list(summarize(p.parse_args().root))
    w=csv.DictWriter(sys.stdout, list(rows[0]),lineterminator="\n")
    w.writeheader()
    w.writerows(rows)
