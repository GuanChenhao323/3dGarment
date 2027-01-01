# S453. Can a retained pair take the correct count without breaking others?

The S452 sum found 279 incorrect counts between shared panel names among 418 solved images. Local probabilities favored the correct count over the current count for 58 errors, and the compatible mass did so for one. Determine how much of that difference is feasibility and how much is preference. The 82 resource failures remain in the analysis.

## Reference-assisted diagnostic

Keep the original Height panel roster. For every pair on that roster, including loops, lock the number of stitches if Height already chose the reference number. Keep all masks, addresses, flips and per-pair options satisfying those locks free. For a link involving a spurious panel the reference count is zero. Penalize a wrong count by one on every pair of panels present in both the generated and required rosters. Minimize the number of remaining errors on these retained pairs. Pairs absent from the vocabulary can never have a positive count. Preserve all nonselected panel skips and the original coverage and action constraints. Do not score operations or use this diagnostic as a prediction. Verify every witness by independently compiling the selected layout.

In addition, require every initially wrong retained count preferred by Local over the original to be correct simultaneously under the same locks. Compare this feasibility test with the positive mass of each individual count under Cover without those locks. Log zero mass separately, since numerical underflow alone cannot certify impossibility. Read the 500 original images, the same 111, 42 and 26 subsets, and stratify the aggregate by whether S452 ran. Report unresolved searches separately and claim no recovery for those. Check the first eight and replay before running 500. No new image model or data.

If more than half of retained errors are jointly repairable without introducing errors on other previously correct counts, prioritize the source of the scores over expanding the stitch vocabulary. If even these privileged repairs barely work, distinguish the cost of the locks from unavailable local options.
