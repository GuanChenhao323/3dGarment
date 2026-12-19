# Can a high-confidence role survive length-based decoding?

This is a follow-up to the [probability audit](material-stages-results.md) on the same development data. It is exploratory. The threshold is the boundary of the previously reported highest band. Of 42 gathers removed there on the original Free matches, 40 were true gathers. That statement does not imply that restoring them produces valid patterns or that the effect holds on other designs.

## Intervention

Use all 500 sealed proposals and the same 195-way distribution trained on declarations. For each generated pair, sum the probabilities over both gather directions in float64. Use no reference matches, geometry or role labels for the following decisions.

- **Declared** uses the previous maximum estimated probability of passing at 3 mm. **Median** uses the most likely role and the median inverse factor on that side.
- **Restore** keeps Declared except where it issues equality and the total gather probability is at least 0.90. At those addresses use the complete Median command, including side and amount.
- **Protect** adds a symmetric check. If the total gather probability is at most 0.10 and Declared issued a gather, restore equality. These two comparisons isolate recovering missed gathers from suppressing spurious ones. Neither check changes a ratio when both decoders choose to gather.

Keep every stitch address, flip, original vector, curve control and placement fixed. Rerun both closure steps and the original bounded projection for altered commands. Reuse a sealed result only on the same design for identical complete commands. For the pilot, regenerate any changed decisions and compare fresh baseline coordinates and solves at the same time. Use the 16 pilot ranks, then the full 500. Seal the drawings before opening any new grades. Deduplicate identical commands only within designs.

## Evaluation and decision

Independently measure the usual T2, full initial correspondence, stable verification, complete instruction recovery, joint success, cuts, IoU, stitch F1 and unseen signed contours. Keep all failures in the denominator. Recompute independent assignments for each new drawing. Report paired differences and 95% intervals grouped by the original signed contours. Count the number of affected designs in the full set and among originally complete designs. Separately measure the local effect on the original Free matches. At modified addresses track actual gather sites, correct side, passes of the directed length before and after the intervention, and changes at untouched stitches. Never use a rematched instruction to grade an original address.

The primary diagnostic asks whether Restore gains correct donor addresses and projected true gather passes at its changed sites over Declared. Also report how often an actual gather switch recovers a verified or joint success. If no original complete design is exposed, the experiment cannot test recovery on those designs. Inspect that support before extending the intervention. Protect measures additional effect of the symmetric check. No change to the production control unless a candidate beats Free, Declared and Median on verified designs, keeps at least their joint counts and does not lose complete matches or either fidelity metric or increase cutting failures versus Free. Keep the 2,000-design test and physical work separate.
