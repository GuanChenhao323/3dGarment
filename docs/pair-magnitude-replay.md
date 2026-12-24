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
