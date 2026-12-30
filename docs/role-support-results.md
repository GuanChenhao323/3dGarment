# S307. When does a training vote help a generated instruction?

[Protocol](role-support.md) · [Prediction](../scripts/project_role_support.py) · [Grading](../scripts/grade_role_support.py) · [Parameter audit](../scripts/audit_role_support.py) · [Eligibility](../scripts/role_eligibility.py)

We reused all 500 paired 8B development images and their Program drawings. Each method had the same generated panels, stitch addresses, and 10 mm movement budget. E used the emitted commands. P used the procedure lookup. S reverted a disagreement to P only if E's role had zero examples at the selected training key. R rotated those decisions halfway around the sorted disagreements within each drawing. Neither mixed policy was trained as a separate generator.

## Before solving

Across 10,000 training examples the reconstructed bank reproduced every modal vote on 301,662 stitches. There were 7,046 sized keys, 2,318 named keys and 8,037 anonymous keys. A physical donor is determined after orienting the two ends and ignoring uninformative anonymous ties. The [transition counts](../reports/role_support_switches.csv) use 0 for equality, 1 and 2 for ease and 3 and 4 for gathering. The odd member denotes the first end in sorted address order.

The audit scores all 14,266 reference requests, including missing ones. Exact requires the correct operation and donor, with absolute parameter error below 10⁻⁶ for ease or gathering. The 3 mm test applies the parameter to the reference receiver. For ease this compares upper limits. Both whole-design measures require complete initial matching.

| Commands | Correct role | Exact | Within 3 mm | Whole exact | Whole within 3 mm |
|---|---:|---:|---:|---:|---:|
| E | 7,006 | 6,483 | 6,557 | 66 | 67 |
| P | 6,968 | 6,519 | 6,604 | 60 | 64 |
| S | 7,097 | 6,560 | 6,636 | 66 | 67 |
| R | 7,038 | 6,504 | 6,581 | 66 | 67 |

[Instruction counts](../reports/role_support_instructions.csv) were reconstructed from the selected operations before any check on the solved boundaries. The difference of 56 exact requests between S and R did not increase the number of exact designs.

## Which requests survive solving?

Each entry under Local includes stable correspondence after rematching, both length checks and instruction agreement within tolerance. The denominator stays at 14,266. Of these, 7,632 had an initial match. For the garment measures, 32 rejections and 11 additional drawings with no matched stitches remain in the 500. There were no solver failures.

| Policy | Equality | Ease | Gather | Local | T2 | Verified | Joint | IoU | Stitch F1 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| E | 5,528 | 185 | 127 | 5,840 | 108 | 76 | 64 | .671157 | .610480 |
| P | 5,569 | 265 | 116 | 5,950 | 104 | 73 | 58 | .671923 | .609740 |
| S | 5,568 | 213 | 128 | 5,909 | 109 | 76 | 64 | .671315 | .611542 |
| R | 5,547 | 210 | 127 | 5,884 | 109 | 76 | 64 | .671426 | .610349 |

The [whole-drawing grader](../reports/role_support_outcomes.csv) recorded 343 repairs and 90 harms for S versus 332 and 140 for E, 296 and 59 for P, and 325 and 118 for R. It checks the common set of evaluable relations. The [local table](../reports/role_support_local.csv) separately reports fixed-map length changes and losses at rematching.

**Primary comparison.** S gained 25 local passes over R. Nineteen designs gained more than they lost and 12 lost more than they gained. The difference was +0.175 percentage points. Its 95% resampling interval was [−0.049, +0.447] by design and [−0.050, +0.451] by contour. Instruction recovery within 3 mm improved by 55 requests before execution. Both results include unmatched requests in the denominator. Although each intervention replaced 314 commands, S touched 106 initially matched stitches and R touched 64. Equal edit counts do not guarantee equal opportunity to affect matched stitches.

S gained 69 local passes against E, with a contour interval of [+0.231, +0.792] percentage points. On [the changed stitches](../reports/role_support_causes.csv) S gained 56 and lost none. Elsewhere it gained 26 and lost 13, including nine losses of correspondence and four fixed-map length failures. Against P it lost 41 net passes, with interval [−0.821, +0.266]. S gained 12 gathers but lost 52 ease requests and one equality against P.

## Why the whole-design result barely moved

Of 250 drawings with disputed roles, [107 received edits and 91 had distinct masks](../reports/role_support_masks.csv). Only [two of the 91](../reports/role_support_eligibility.csv) had complete initial matches. On those two, both S and R passed 53 of 68 local checks and neither verified a design. The other 89 contributed the entire net advantage of 25 passes. Both policies left the same individual Verified and Joint outcomes as E. The one extra T2 pass was on an incomplete drawing.

**Decision.** Do not advance S to an end-to-end experiment. It missed the registered comparison with P and the lower bound against R. The whole-design tie offers little evidence about choosing between the policies on complete drawings. Future generation work should address missing contacts before relying on a selector to refine the commands. Keep the [ongoing search for alternative graphs](edit-margin.md) independent of these scores.

## What the alternatives address

[PatternGSL](https://arxiv.org/html/2606.24564v1) reconstructs stitches by panel ID and filters invalid references. Filtering a reference cannot supply a missing contact. [SewFusion](https://arxiv.org/html/2609.23548v1) trains its panel geometry predictor with generated topology contexts. We keep that distinction between errors in the context and errors in drawing the panels. A coarse-to-fine [seam reconstruction method](https://arxiv.org/html/2607.21213v1) infers connections and segment correspondences from existing panel geometry. An image-only comparison could apply it to generated panels, with failure to draw a piece retained in the denominator. It would lose that comparability if given target panels. The [PatternGSL](https://github.com/Lagrangeli/PatternGSL) and [SewFusion](https://github.com/Jason96A/SewFusion) repositories inspected on 30 December contained project pages. We did not verify executable generation checkpoints there or count them as evaluated methods.

In [S284](seam-subdivision-results.md), 14 of 16 unfamiliar multigraphs with the right panel count and wrong stitch count also had the wrong contact graph. Even allowing arbitrary subdivision cannot resolve those partner errors. Those 16 came from the separate Height study. Its cases and outcomes do not enter S307.

## Reproduction

Use the private [paired 8B archives](paired8-results.md) and [shared request records](shared-targets-results.md). Set VAL to the development validation directory, ADR to the canonical address archive, REFS to the independent reference file and ROOT to the study root containing shared_targets. The fit directory and paired training manifest must remain in their original locations. Use the repository root, the study environment and a single CPU thread.

```bash
export PYTHONPATH="$PWD:$PWD/scripts:$HOME/GarmentCode"
export PYTHONHASHSEED=264 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export CUDA_VISIBLE_DEVICES="" NUMEXPR_NUM_THREADS=1
set -eu
for step in --first ""; do
    python -B scripts/project_role_support.py "$VAL" "$ADR/inputs/generated" "$ROOT" $step
done
for script in grade_role_support audit_role_support; do
    for step in --first "" --published; do
        python -B "scripts/$script.py" "$VAL" "$ADR" "$REFS" "$ROOT" $step
    done
done
python -B scripts/role_eligibility.py "$ROOT"
python -B scripts/role_eligibility.py "$ROOT" --published
python -B -m pytest -p no:cacheprovider -q tests/test_role_support*.py
```

Use a fresh private destination for a new run, retaining the verified shared_targets prerequisite there. The publication checks can also run on their own against the sealed archives. The [paired intervals](../reports/role_support_pairs.csv) use 10,000 multinomial draws with seed 1212. Each replicate pools successes and requests from the sampled units. The design and contour analyses sample 500 and 325 units respectively. The reported differences and percentile bounds are in parts per million. Positive and negative count designs by the sign of their within-design differences in both analyses. These development intervals describe sensitivity to resampling after prior exploration.
