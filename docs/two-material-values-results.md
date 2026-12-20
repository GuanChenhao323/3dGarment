# Two additional values often need the same type

[Protocol](two-material-values.md) · [Counts](../reports/twovalues_counts.csv) · [Decision](../reports/twovalues_gate.csv) · [First calculation](additional-material-values-results.md)

The second computation reproduced every design's direction feasibility and every minimum up to two extra numbers, grouping higher minima together. Of 43 first proposals requiring exactly two new values, 37 needed **two distinct gather multipliers**, four needed one gather multiplier and one ease cap, and two needed two ease caps. No design in this group admitted a second combination of types. All four unfamiliar contours in this group required two gathers.

| Additional numbers permitted per design | Complete instructions with privileged selection / 500 |
|---|---:|
| No new numbers | 118 |
| Two ease caps | 128 |
| One ease cap and one gather multiplier | 150 |
| Two gather multipliers | 175 |
| Two values of freely chosen types | 189 |
| Arbitrary values, existing role offers only | 201 |

The fixed-type counts allow using just one slot or neither. The most favorable fixed allocation falls short of free types by 14 designs. We will retain two separately typed values as a hypothesis for a learned predictor. This experiment gives it the correct choices and associations at scoring. It does not estimate the performance of a learned model. Of the 42 novel graphs none offered all correct roles, so even unlimited additional values made no difference to that group.

## Independent verification

The verifier uses the same drawings, references, role comparison and signed order definition. It replaces the [first calculation](additional-material-values.md) of minimal requirement sets and interval packing with direct coverage masks for each candidate. It enumerates zero, one and two tagged lower endpoints, evaluates the numerical inequality for each directed seam and tests perfect component matching with those candidates available. Another test permits every value. This avoids dependence on the first implementation's interval merging and dominance pruning. The archived classifications are read after computing the alternatives for each design. The code checks the type choices on one-value designs as well.

After the first calculation, run `python -B experiments/structure/two_material_values.py "$star" "$paired" "$refs"` with `--first`, without it and with `--published`. Revision bd79524a. Pilot e9aaedd6, full 5481d4f7.
