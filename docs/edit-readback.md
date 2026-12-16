# Is a stored gather amount useful after projection?

[PatternGSL](https://lagrangeli.github.io/PatternGSL/) demonstrates editing through explicit pattern parameters. [PerfectTailor](https://pubmed.ncbi.nlm.nih.gov/38498734/) addresses local scaling when transferring edits to an existing design. We ask a narrower question. Given an already projected, image-generated parent and the address and direction of a gather to increase by 5%, does using the predicted scalar help more than measuring the two curves?

## Matched interventions

Keep the [previous experiment](message-edits.md) on development ranks 113 through 500, the same 388 inputs, and the same first predicted gather in output order whenever available. Every policy receives the projected parent, its connections, the chosen pair, its donor and the 5% change. None receives the target pattern or its program. Even the geometry policy benefits from the original projected drawing and the selected address. This experiment cannot establish detection of the gather or independence from program supervision.

* Repeat and Stored are the archived unchanged and edited requests. Replay both on the first eight inputs. Stored multiplies the scalar in the model program by 1.05.
* Read replaces just the selected scalar with the parent's donor arc length divided by the receiver arc length, using at least one because the supplied direction has a designated donor. Increase by 5% without rounding. Record how often the floor was needed.
* Visible uses the Read target. Rebuild all other instructions from the parent using the [existing length rule](rule-recovery.md). This removes access to all other predicted requests.
* Default replaces only the selected scalar by 1.10 before the same increase. This tests the [recurrent ratio](gather-attribution-results.md).

Use the same solver, order, cut protection and fresh per-vertex L1 limit of 10 mm for all arms. Freeze predictions before reading the independent labels. First exercise ranks 113 through 120, then check that the full run replays the pilot. Keep solver failures, selection failures and missing correspondences in the accounting. No change to the held-out test.

## Primary endpoint and decision

Reproduce the archived audit on all inputs. Rematch each modified output. A hit requires the same addressed correspondence and a residual of at most 3 mm against the separately increased reference ratio. The primary contrast is Stored minus Read among the 134 previously identified stable targets. Calculate the paired 95% percentile interval using 10,000 design resamples and seed 1212. Also report all 388 inputs with noneligible cases contributing no hit, the 46 stable targets newly outside tolerance, the earlier amount-correct and complete subsets, unseen targets and new graphs. These are development comparisons on a previously studied subset.

For each intervention check losses on other originally passing reference stitches at fixed addresses, changed target matches, solver failures, cutting defects and full stable correspondence with the entire edited reference program satisfied geometrically and no cut defect. This last check does not include T2. Reuse the archived definition. Count failures separately from valid geometries for harm and cutting diagnostics.

Support a benefit of retaining the scalar for this task only if the primary interval is strictly positive, Stored beats Default on stable hits, and Stored loses no full successes in aggregate versus Read. An interval spanning zero is inconclusive. If Read is stronger, test whether a measurement-based edit can preserve the other instructions before preferring the stored scalar. Compare Read to Visible to diagnose the value of the remaining program at the same numerical target. Distinguish all such comparisons from the effect of applying any edit versus Repeat.
