# Where does the paired stitch F1 difference arise?

The [paired fidelity analysis](paired-fidelity-results.md) identifies which images contribute to the mean difference. The [direction check](paired8-direction.md) also scores the flip on each matched pair. Now isolate successive restrictions on how many stitches can match. Keep every image and the original checker. None of these bounds is a new match for verification.

## Accounting from a fixed panel assignment

Use Geometry raw, Geometry with Procedure, Program raw and Program with Emitted, first on eight and then all 500 sealed development cases. Use the actual independent geometric panel match for each drawing, recomputed after projection. Report the original F1 and the variant requiring a correct flip. Reproduce both per design. A rejected generation loses the entire unit score to rejection. For an accepted design with m predicted and n target stitches, each match contributes 2/(m+n). Compute the following nested limits in units of matches.

1. The smaller of m and n.
2. Half the sum of the smaller stitched degree at each paired panel under optimal degree sorting, rounded down. Pair degrees in descending order and pad the shorter list with zeros. A self join consumes two ports. Sorting maximizes the sum because exchanging an inverted pair cannot decrease it.
3. The same floor using the evaluator's assigned panels. Unmatched panels contribute nothing.
4. Sum the smaller multiplicity for every unordered pair of mapped panels, including loops. For the flip-aware metric subdivide each pair by flip before summing. This maximum can be realized if each sewn edge may map independently within its assigned panel and need not preserve order or position. Each stitch uses distinct ports. Pair the stitches within each cell and choose the endpoint correspondence consistent with their panels. Validate this construction. It is an upper bound for the real matcher.
5. The observed stitch hits, under the same flip convention, keeping the frozen edge matcher.

Charge the successive losses to total stitch count, degree distribution, panel assignment under the degree relaxation, pair multiplicity under that assignment, and edge correspondence. The split is ordered, not causal. For example, changing a panel assignment can also change the pair multiplicities. The last term includes real design differences as well as assignment errors. It does not estimate recoverable score.

## Paired contrasts

Compare Program with Emitted to raw Geometry and Geometry with Procedure. Split the first contrast at raw Program to separate independent drawing generation from projection. Report the same decomposition on the 452 inputs accepted by both generators. Compute paired descriptive intervals (10,000 resamples of designs, seed 1212) for each contribution to the overall difference, allowing positive terms to cancel negative ones. Geometry and Program have fixed stitch lists through projection, so the first three losses through degree distribution must remain unchanged within an arm.

Choose what to investigate using the larger net deficit on the common accepted set between the restrictions through assigned panel pairs and the final edge correspondence, comparing Emitted against raw Geometry on the original metric. If the two interval estimates both include zero, report the uncertainty and avoid selecting a method from this result alone. Check whether requiring matching flips changes the direction of the comparison. Leave all original scores and reserved procedures unchanged.
