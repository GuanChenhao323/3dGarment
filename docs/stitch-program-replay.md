# Replaying a generated stitch program

This example starts after decoding the paired image generator. It uses two hand-written patterns. A sleeve has a curved lower edge with a 205 mm chord, and a cuff has a 180 mm straight edge. The separate reference has a 225 mm chord and requests 1.25 units of sleeve fabric per unit of cuff.

From the checkout root in a Python 3.10+ environment with NumPy, SciPy and PyYAML, run

```sh
python -B scripts/project_stitch_program.py examples/stitch_program/program.json --reference examples/stitch_program/reference.json --out replay
python -B -m sewable.cli check replay/predicted.pattern.json
python -B -m pytest -q -p no:cacheprovider tests/test_project_stitch_program.py
```

The last command needs pytest. Choose a fresh output directory each time.

| Output | Own error before → after (mm) | Independent T2 | Independent strict |
| --- | ---: | ---: | ---: |
| raw | — | 0 | 0 |
| equal | 25.26 → 2.99 | 0 | 0 |
| predicted | 15.79 → 2.99 | 1 | 1 |

## What the two checks measure

The equal arm minimizes the difference in arc lengths. The predicted arm uses the absolute difference between the sleeve arc length divided by 1.25 and the cuff length. Both start from exactly the supplied geometry. A 10 mm limit applies to the sum of absolute coordinate changes per vertex. This can leave an unsatisfied request. The local step targets 2.99 mm and checks the nonlinear residual afterward. It does not guarantee convergence.

The second command loads the saved pattern with its adjacent constraints. This checks its own instructions. The example can show a gather warning near the tolerance and a missing grain warning. Neither is a T2 failure. There is no cutting, draping or production claim for this sample.

The independent score appears only in `report.json` when a reference is supplied. The [paired scorer](../scripts/score_stitch_program.py) matches the raw geometry once for T2, requires a match and checks all generated stitches. Unmatched stitches use equality. Strict additionally requires complete initial correspondence. IoU and F1 use the resulting drawing for each arm. See [the metric hierarchy](paired8-results.md) for the additional requirements of verified and joint scores. The scorer also runs a reference-informed diagnostic internally. Its solution is discarded. The script checks the replayed blind patterns against the earlier projections before saving.

## Input and output contract

- Supply one full millimetre JSON object like [program.json](../examples/stitch_program/program.json). A stitch contains two zero-based edge addresses and a flip bit. The relation at the same position is `0` for equality, `["ease", side, fraction]` for bounded ease or `["gather", side, ratio]` for gathering. Side 0 names the first address as the longer edge, side 1 the second. The quadratic control is offset from the chord midpoint. See the [decoder](../sewable/gen/stitch_program.py).
- Use `--arm geometry` with a geometry-only file without the relations field for raw and equal alone. Omit `--reference` for blind use. A reference must be a separate full program. An invalid instruction in program mode stops the export. For batch research use the paired scorer, which counts failed generations in the denominator.
- Each `*.pattern.json` stores native geometry. Solved files also carry the requested stitch metadata and matching `*.constraints.json` sidecars. The raw output is unlabelled. Native serialization rounds coordinates to four decimals in millimetres. The requests section includes per-seam residuals before solving, after solving and after reading the rounded geometry. The independent evaluation uses full solver precision.
- The [paired protocol](paired-validation.md) documents how to obtain the actual predictions. This synthetic run tests the interface and has no bearing on model accuracy or the reserved test.

## Private archive check

With the original server archive, run `python -B scripts/verify_stitch_replay.py ROOT REFS` where ROOT contains `validation8` and `score_validation8` and REFS is the frozen validation JSONL. This checks the input and score hashes, generated texts, validation identity, rejection status, decoded geometry, sidecar validity and individual grade fields. It writes no archive files.

In the eight-image development pilot the two generators each had six rejected outputs and two accepted ones. The four accepted outputs yield ten records across raw and solved variants, including the unmatched case. All ten agreed with the archived geometry and score fields. All six solved sidecars validated after loading. These are implementation checks on existing cases.
