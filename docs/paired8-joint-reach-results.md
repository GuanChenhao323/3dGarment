# S446. Does a different solve have room to improve the simultaneous count?

[Rank join](../experiments/structure/paired8_joint_reach.py) · [Counts](../reports/paired8_joint_reach.csv) · [Aggregate check](../tests/test_paired8_joint_reach.py)

This retrospective check follows [S445](paired8-free-edge-competition-results.md). We compared the [S198 endpoint bounds](signed-panel-reach-results.md) with the [S444 solutions](paired8-signed-residual-results.md) for the same generated drawings. Both studies index the original 500 images by the frozen rank. We checked the two receipt hashes, every case hash, ranks, source identities, signed support and initial correspondence groups. Only S198's raw endpoint intervals and predicted commands enter. Its separate protected projection and its solves with reference declarations never enter this comparison.

On each drawing consider **all** correspondences that preserve the signed sewing order. A simultaneous pass requires a single map with every instruction correct and every projected reference length within 3 mm. A solver can change coordinates but must keep the original instructions, pin arc endpoints, keep Bézier controls fixed and move each vertex at most 10 mm in L1. S198 relaxed shared vertices when bounding the lengths. Every simultaneous solution must therefore survive the interval screen on a map with correct commands. We checked that nesting for every signed drawing.

| Drawing and original match | Signed | No command map | Commands possible but intervals exclude all such maps | Survives, unsolved | Simultaneous pass |
|---|---:|---:|---:|---:|---:|
| Geometry + Procedure, incomplete | 48 | 36 | 0 | 0 | 12 |
| Program + Emitted, incomplete | 56 | 37 | 5 | 0 | 14 |
| Geometry + Procedure, complete | 141 | 71 | 2 | 3 | 65 |
| Program + Emitted, complete | 126 | 59 | 3 | 0 | 64 |

For the incomplete matches, every interval survivor already has a simultaneous witness. Improving the optimizer alone cannot raise this count. It might still change stability, fidelity, or full verification under the actual geometric matcher. Three originally complete Geometry drawings remain undecided by the relaxation. An interval survivor need not admit a consistent joint displacement. All counts condition on signed compatibility. They do not measure end-to-end success.

The next method comparison should concern how to generate the initial shapes and commands together. Reference reassignment, additional optimization of these same requests and repeated evaluation on the same images cannot establish generalization.

## Reproduction

Run revision d83e5808 with the original two sealed archives in ROOT. No case data are written. The full output should match the published table byte for byte on Linux.

```bash
python3 -B experiments/structure/paired8_joint_reach.py "$ROOT"
python3 -B experiments/structure/paired8_joint_reach.py "$ROOT" --full | diff - reports/paired8_joint_reach.csv
python -B -m pytest -q -p no:cacheprovider tests/test_paired8_joint_reach.py
```
