# A geometry-only fallback recovered the same verified edits as the declaration diagnostic

[Protocol](envelope-projection.md) · [Responses](../reports/envelope_projection.csv) · [Paired contrasts](../reports/envelope_projection_pairs.csv) · [Solver](../experiments/structure/envelope_projection.py)

This is an edit study on 58 raw Program drawings from the 500-image development set. It retains all 888 attempted edits including 20 unavailable spans. We test whether the response needs a command when its starting geometry was already independently verified. The geometry generator trained with instruction targets. The [transfer study](resize-transfer.md) changes the generator.

## One joint solve

| Constraint source | Passed | Certified | Mean pass rate across parents | Additional movement in mm |
|---|---:|---:|---:|---:|
| Guarded equality G | 728 | 437 | 80.42% | 11.214 |
| Measured ratio with 3 mm tolerance | 503 | 264 | 57.96% | 9.976 |
| Band | 624 | 390 | 68.58% | 9.085 |
| Envelope | 735 | 601 | 81.18% | 10.157 |
| Emitted | 718 | 379 | 79.31% | 9.308 |
| Lookup | 705 | 381 | 77.16% | 9.219 |

Envelope minimizes the largest violation per seam across all legal commands consistent with the initial lengths. The [finite reduction](resize-choice.md) uses extrema of the inverse multiplier. The nonlinear check certifies the resulting lengths conditional on an initially valid parent and the original addresses. It provides no guarantee for simulation, fit or unseen inputs.

Against G, Envelope gained nine edits and lost two. Neither of those two G responses preserved all possible commands, even though both preserved the actual declarations. Envelope saved 1.208 mm on the 726 joint successes, with a descriptive 95% bootstrap interval of [0.429,2.399] mm saved across 19 named stitch graphs. Its gain in mean success was +0.75 points [0.00,2.04]. The number of certified edits increased by 164.

## Two solves and frozen selection

The same Robust selector checks cuts, summed worst excess and total additional movement. G is always the first option. The final column counts the union after scoring, which no selector consulted.

| Second response | Robust passes | Certified | Mean movement in mm | Fallback passes | Union |
|---|---:|---:|---:|---:|---:|
| Loose | 745 | 466 | 10.987 | 745 | 745 |
| Band | 753 | 466 | 10.376 | 753 | 753 |
| Envelope | 737 | 601 | 10.283 | 737 | 737 |
| Emitted | 748 | 461 | 10.350 | 748 | 748 |
| Lookup | 748 | 461 | 10.349 | 748 | 748 |

The primary comparison failed. G plus Envelope lost 16 edits and gained five relative to G plus Emitted. More guarantees came with fewer independent successes. G plus Band gained five without losses against G plus Emitted and saved 0.003 mm on joint successes. Its mean success difference was +0.54 points with a graph interval [0.00,1.56]. It tied the [independent diagnostic](resize-guard-results.md) on all 888 success flags. Summed unpinned movement agreed to a micrometre on only 550. Equal success flags do not identify the same geometry, operation or numerical intent. The Band result is a secondary observation. The selector reached the union in all five comparisons on these same inputs. We next check a different generator, reusing the images and retaining eligibility failures.

Run `predict_envelope_projection.py` with the three [S111 predictor arguments](resize-parents-results.md), then `grade_envelope_projection.py` with the four S111 grading arguments. Use the `experiments/structure` directory and append `--published` on the private archived runs.
