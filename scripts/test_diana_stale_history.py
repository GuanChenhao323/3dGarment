"""Distinguish an authorized sleeve revision from an identical unintended replacement."""
import argparse
import csv
import json
from pathlib import Path
import sys

import numpy as np


def explore(data,book):
    if data["archive"]!=book["archive"]:
        raise ValueError("codebook does not describe this drafting archive")
    by_step={r["step"]:r["id"] for r in data["midpoints"]}
    loss=np.array(data["losses"])
    choices=book["direct"]["marks"]
    centers=book["direct"]["centers"]
    for step,source in by_step.items():
        for delta in (10,20):
            changed_step=step+delta if step+delta<=80 else step-delta
            revised=by_step[changed_step]
            # Both interpretations share the received cut, old mark and cuff.
            # Only a witnessed authoring operation can refresh the direct record.
            old,updated=centers[choices[source]],centers[choices[revised]]
            pair=loss[[source,revised]]
            yield dict(scale=data["scale"],body=data["shape"],step=step,donor_step=changed_step,
                       points=delta/10,source_id=source,revised_id=revised,
                       any_common_lower_bound_mm=float(loss[source,revised]/2),
                       best_common_native_mm=float(pair.max(axis=0).min()),
                       stale_fault_mm=float(pair[0,old]),stale_revision_mm=float(pair[1,old]),
                       refreshed_fault_mm=float(pair[0,updated]),refreshed_revision_mm=float(pair[1,updated]),
                       trusted_worst_mm=float(max(pair[0,old],pair[1,updated])),
                       record_changed=int(choices[source]!=choices[revised]))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    root=p.parse_args().root
    rows=[]
    for table in sorted(root.glob("history-coding-table-*.json")):
        book=table.with_name(table.name.replace("coding-table","codebook"))
        rows.extend(explore(json.loads(table.read_text()),json.loads(book.read_text())))
    writer=csv.DictWriter(sys.stdout, list(rows[0]),lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
