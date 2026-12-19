# How much cloth should the longer side contribute?

[Protocol](restored-amounts.md) · [Stage counts](../reports/ramount_scores.csv) · [Paired changes](../reports/ramount_pairs.csv)

The [role intervention](protect-gathers-results.md) found the longer side of 40 confirmed gathers but met the requested length at only two. We changed the multiplier at precisely those sites, which came from 35 development images. Selection required a reference match. Even the predicted alternatives here use this privileged selection.

| Multiplier on the same side | Correct amount | Ideal lengths pass | After closure | After projection | Verified designs |
|---|---:|---:|---:|---:|---:|
| Conditional median (Restore) | 2 | 2 | 2 | 2 | 0 |
| Highest predicted pass probability (Mode) | 4 | 4 | 2 | 4 | 1 |
| Nearest inverse multiplier on the grid (Grid) | 40 | 40 | 35 | 40 | 1 |
| Reference (Exact) | 40 | 40 | 35 | 40 | 1 |

The first four counts use the original Free correspondence and a 3 mm tolerance on 40 joins. Verification uses fresh correspondence and every requirement for each of 35 designs. Mode gained four and lost both original passes. Mean absolute length error at the reference scale rose from 34.818 to 36.523 mm. Grid reduced that error to 0.859 mm. The current 97 choices suffice on these sites. Choosing the right amount remains difficult, even with the right direction. Only five of the 40 needed final projection to recover a pass under Exact.

## Why success stayed local

The same 29 initially incomplete designs remained incomplete under every intervention. The six originally complete designs contained eight restored gathers. All eight reached the reference length under Exact and Grid. On these six, 27 other originally matched seams were still out of tolerance after Exact. Across the 35 designs Exact fixed three other seams and broke none. Only four designs had complete correspondence on independent reassessment.

The [paired diagnostic audit](../reports/condrestore_audit.csv) accounts for all 34 failures under Exact. At projection entry, 31 designs had incomplete correspondence. The other three had a complete match and at least one length error after projection. These categories give priority to incomplete matching. Cutting failed on 11 of the 35 designs and can overlap either category. Across the original matched addresses, 33 designs retained at least one other length error. Mode and Exact passed on the same single design.

## Reproduction

Use the [material experiment arguments](material-choice-results.md#reproduction) and the sealed protection, stage and cardinality archives. The drawing step has access to the selected addresses and reference amounts. Run it before independent scoring.

```bash
for phase in "" --grade; do
  for flag in --first ""; do
    nice -n19 "$py" -B scripts/restored_amounts.py "${render[@]}" "$paired" "$refs" ${phase} ${flag}
  done
done
```

Repeat each phase with `--published` in place of the pilot and full flags to reproduce the archived outputs. The drawing receipts begin with `025d82e4` and `586c17e7`. The grading receipts begin with `30e50e79` and `7bc2b8fe`. The [blind comparison](conditional-restoration.md) removes the reference selection and includes every design.
