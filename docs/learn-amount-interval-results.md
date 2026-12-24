# S215. Learning to interpolate adds one complete gather program

[Protocol](learn-amount-interval.md) · [Replay](learn-amount-interval-replay.md) · [Counts](../reports/amount_interval_counts.csv) · [Paired differences](../reports/amount_interval_effects.csv) · [Errors](../reports/amount_interval_errors.csv) · [Decision](../reports/amount_interval_gate.csv)

The question was whether a learned rule could reach the [33 potentially recoverable programs](conditional-amount-coverage-results.md) using the observed ranges of candidate ratios. For 296 images with a gather distinguishable from 1.10 at 3 mm, 143 generated orders were compatible. Of those, 70 placed every gather on the correct seam with the right donor. No adjustment of predicted ratios can change these two counts.

## Autonomous prediction

Each arm kept the same 2,477 predicted requests in 500 drawings. Four-input models combined the original prediction, 1.10, a training lookup and a local geometry regression. Six-input models also received two image regressions. All models use the image indirectly through the initial prediction. The same 8,748 training requests from 1,309 designs fit the four models for 24 epochs. The 44,334 bank requests came from a separate set of 8,000 training designs. The ratios were sealed before reference scoring.

| Estimate | Hits on 740 matched requests in 296 images | Complete out of 296 | Gained / lost vs Original | Complete out of 500 | Mean error on 70 (mm) |
|---|---:|---:|---:|---:|---:|
| Original |128|2|0 / 0|144|28.565|
| Uniform |136|0|0 / 2|142|29.997|
| Mean 4 |141|2|2 / 2|144|28.100|
| Mean 6 |141|2|2 / 2|144|27.752|
| Tolerance 4 |153|3|1 / 0|145|28.426|
| Tolerance 6 |149|3|1 / 0|145|28.415|

A hit is a correctly directed gather with independent receiver-equivalent error at most 3 mm. Individual hits include partial programs. Complete requires a compatible signed order, every gather with the right donor, no extra gather and all amounts within tolerance. It includes drawings with no required or generated gathers. No cut or solver criterion enters this count. Error averages over requests within each design and then equally across the 70 designs.

Tolerance 6 gained 0.34 percentage points over Original on the 296. The 95% paired intervals were [0.00, 1.01] by image and [0.00, 1.09] by signed order. The error difference was −0.150 mm with intervals [−0.383, 0.088] and [−0.424, 0.070] mm. Tolerance 4 and 6 passed exactly the same designs across the 500. Every arm recovered four complete programs on the 111 unfamiliar contours and zero on the 42 novel graphs. The paired table expresses changes in millionths of a proportion or millionths of a millimetre.

## Why did the bound overstate what the model could achieve?

An [independent replay](../experiments/structure/check_amount_interval.py) verified every output using NumPy and every error on the 70 with directly measured receiving arcs. The following [breakdown](../reports/amount_interval_diagnostic.csv) uses the reference to diagnose Tolerance 6. Inside means that every tolerance band overlaps the available candidate interval at its own address. A single scale can multiply all of the design's predicted ratios by the same positive number. We give this scale access to all the correct answers and allow it to leave the candidate interval while keeping ratios in [1.1, 3].

| Group | Complete | One miss | Multiple misses | Ratios too low / high | Complete with best single scale |
|---|---:|---:|---:|---:|---:|
| Inside, 33 |3|4|26|13 / 109|7|
| Outside, 37 |0|2|35|137 / 37|5|
| All directed, 70 |3|6|61|150 / 146|12|
| Previous amount gains, 13 |1|2|10|9 / 39|3|

The final row overlaps the first two. Aggregate errors in opposite directions nearly balance, yet their distribution differs sharply with reachability. Reachability depends on the answer and cannot select a correction at inference. Even an ideal scale chosen separately for each design would leave 58 of 70 incomplete. Of the 13 earlier construction gains, ten had feasible intervals but only one had a complete Tolerance 6 program. This does not establish a construction gain on that design.

## Decision

Three falls below the registered five. Both tolerance models had identical complete outcomes. Keep the previous generator and do not run construction on the mixtures. The experiment neither establishes an advantage for the two direct image estimates nor rules out other visual representations. Prioritize which panels and directed joins the generator proposes. Missing or misdirected sites already exclude 226 of the 296 before checking a single number.
