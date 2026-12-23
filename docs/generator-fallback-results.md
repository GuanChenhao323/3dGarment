# Local validity does not detect the complementary drawings

[Protocol](generator-fallback.md) · [Results](../reports/generator_fallback.csv) · [Paired changes](../reports/generator_fallback_pairs.csv) · [Unions](../reports/generator_room.csv)

The [Vector](joint-ease-results.md) system draws outlines from an image-conditioned sewing plan with a learned local vocabulary. The two [8B generators](paired8-results.md) draw coordinates and pairing sequences. We kept the 500 image inputs, original correspondences, independent checks, budgets and frozen solutions. Program executes its emitted requests. Geometry executes a training lookup. A further control applies that lookup to the Program drawing. Inference with a fallback uses a second generator. The architecture and training procedures differ between Vector and 8B.

| Choice | Direct draws used | Complete | T2 | Verified | Joint | Cut failures | IoU | Stitch F1 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Vector | 0 | 184 | 181 | 115 | 91 | 80 | .740994 | .769419 |
| Program | 500 | 126 | 108 | 76 | 64 | 38 | .671157 | .610480 |
| Geometry | 500 | 141 | 109 | 76 | 63 | 28 | .680168 | .626655 |
| Program fallback | 3 | 183 | 181 | 115 | 91 | 77 | .740502 | .768204 |
| Geometry fallback | 5 | 181 | 183 | 115 | 91 | 75 | .740580 | .766451 |
| Program with lookup fallback | 2 | 183 | 182 | 115 | 91 | 78 | .740897 | .768289 |
| Program fallback by cuts alone | 58 | 181 | 173 | 115 | 91 | 22 | .737745 | .749475 |

The fixed direct rows include 32 and 26 rejections respectively, with zero credit and no cut recorded for a missing output. The primary fallback switched when only the second response passed both the cut check and its own requests. It removed three cutting failures and lost one initial correspondence. It produced no verification or joint changes. Both paired intervals for both endpoints are [0, 0] in percentage points. The switches frozen using Program with lookup gave the same conclusion on emitted execution, as did the reverse crossing. Using cuts alone lost .019944 in mean stitch F1 relative to Vector.

Using the answers for selection would yield 123 verifications for Vector or Program and 128 for Vector or Geometry. These are separate unions. All eight Program-only successes and ten of the thirteen Geometry-only successes lacked complete initial correspondence on Vector. The remaining three Geometry-only cases had complete matches and clean cuts. None of the 111 unfamiliar reference contours gained a verification from either alternative even under reference-assisted selection. We keep Vector and inspect why the initial matches fail. A self-consistent drawing can describe a different design.

## Reproduction

Run `experiments/structure/predict_generator_fallback.py ROOT VALIDATION DRAW`, then `experiments/structure/grade_generator_fallback.py ROOT VALIDATION GRADE PAIRED REFS`. ROOT contains the [Joint archives](joint-ease-results.md). Use the [8B validation](choose-drawing-results.md) and direct-address inputs and grades, the earlier paired directory and the original validation references. Both manifests must identify the same validation geometry records and reference file. Use `--published` to check the sealed predictions and scores. Each script checks eight inputs before all 500.
