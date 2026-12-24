# Replaying the seam direction and magnitude intervention

[Protocol](pair-magnitude.md) · [Implementation](../experiments/structure/pair_magnitude.py) · [Unit checks](../tests/test_pair_magnitude.py)

Use the [existing server environment and paths](sewn-spacing-replay.md). This is a reference-assisted diagnostic on already generated panel graphs. It uses the original 500 image features, saved vector proposals, controls and frozen S206 addresses. Only the 301 compatible images have a correspondence at which a target ray and magnitude can be supplied. The other 199 remain in every full-population denominator.

```bash
taskset -c 27 "${cpu[@]}" -m pytest -q -p no:cacheprovider tests/test_pair_magnitude.py
taskset -c 27 "${cpu[@]}" -m experiments.structure.pair_magnitude "$ft" "$data" "$serial" "$plain" "$star" "$paired" "$refs"
```

After publication, append `--published` to the second command to replay the results from private inputs and compare them with the public tables. The program first checks the unchanged Free drawing and the original predicted closure for every compatible image. The control has to reproduce the independently measured cut status, number of residual violations and rigid RMS. Duplicate goals within an image can point to an identical earlier drawing. Rejected constructions contribute zero to all pass counts.

For each stitch let p be the two predicted length goals, u the unit vector prescribed by the target gather (or the equal-length direction), and m the Euclidean norm of the two measured reference lengths. The original arm keeps p. Direction produces ‖p‖u. Magnitude produces mp/‖p‖. Both produces mu. Global gives each pair the same multiplier on ‖p‖u to match the overall norm. Project uses the dot product of the original **unconstrained** lengths with u as magnitude. This last projection can change both factors. Magnitudes include ordinary seams as well as gathers, so an improvement with Both does not identify a particular source of scale information available at inference.

Code 2f1801be completed four unit checks and the eight-image pilot. The pilot receipt was `1e4435f60dfef645447d9d1999480abf928885443a686ac6925c7cb2e5f914c0`.

## Verification after the zero-length correction

The full run at 2f1801be stopped on a single zero reference side after crossing 300 inputs. Its eight original records remain in `pair_magnitude`. The application at 0cc0ca8e uses `pair_magnitude_checked`. The [protocol addendum](pair-magnitude.md#single-zero-length-side-in-the-reference) records which checks changed. The second pilot digest was `3937c87df6aa948d438eeb0d0058e66a87deda589a174dffc4c5b0111dd6c102`. The drawings, saved goals, source inputs and per-design measurements for all eight agreed with the original pilot. Only the code receipt and new zero count field differed.

After the corrected run finishes, use the full digest reported in the results in place of ARCHIVE. The [independent check](../experiments/structure/verify_pair_magnitude.py) enumerates the ordered panel edges and their successors directly, compares both sides with the model input indices, and recomputes all six length allocations with double precision scalar calculations. It reads the referenced instruction and ordered donor on the original target. It rejects any absolute discrepancy larger than 0.00002 mm plus two parts per million of the expected length. The [sensitivity check](../experiments/structure/pair_magnitude_sensitivity.py) compares both pilots, reconciles counts to all 500 cases and gives zero credit on the three affected designs. It retains the original denominators.

```bash
taskset -c 27 "${cpu[@]}" -m experiments.structure.verify_pair_magnitude "$star" "$paired" "$refs" ARCHIVE
taskset -c 27 "${cpu[@]}" -m experiments.structure.pair_magnitude_sensitivity "$star" ARCHIVE | diff -u reports/pair_magnitude_sensitivity.csv -
```
