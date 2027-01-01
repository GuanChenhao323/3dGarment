# S496. Which seam repairs survive panel identity protection?

[Protocol](local-identity.md) · [Scores](../reports/local_identity_scores.csv) · [Paired estimates](../reports/local_identity_pairs.csv) · [Union test](../tests/test_local_identity_tables.py)

On 500 Program drawings, restoring selected vertices retained 287 net directed repairs, compared with 220 after restoring entire drawings on the same alerts. Its gain in mean stitch F1 over [Least](protect-raw-results.md) was .000745 [−.001208, .002615]. This misses both the .001 point requirement and the positive lower bound. We keep Least as the starting point for this diagnostic. The original generation comparison remains unchanged.

![Changes in stitch F1 and net repairs per 100 attempts](../paper/local_identity.svg)

## Two ways to undo a correction

The generator kept the same pairs throughout. The evaluator can still match a projected panel to another target panel, changing measured stitch F1. In the [original projection](paired8-panel-switch-results.md) that panel assignment changed on 133 images. The decision here uses only distances to the drawing's own initial outlines.

Each trial starts from the same generated panels and [two sets of instructions](protect-raw.md). Emitted uses the image model's commands as primary. Procedure uses a training lookup as primary. Least is their previous protection rule, run separately in each order. We leave a drawing alone if every primary request passes. Otherwise a trigger means that at least one panel is closer to another original panel than to itself. Whole restores all original coordinates. Local keeps or restores individual vertices while protecting the requests that passed at the original coordinates under either set of instructions.

For a particular panel, fixing its vertex bits fixes the cost to every raw outline. A failed nearest-neighbor test therefore rules out the entire combination for this panel regardless of the other panels. We exclude that combination and minimize reverted travel again. Each remaining binary solution has to satisfy the original length protections. The first solve with no remaining alert minimizes reverted travel under those conditions, before the final cut and short-edge checks. The [synthetic test](../tests/test_local_identity.py) checks this against all 64 masks on four panels. The constraint does not guarantee that matching to an unseen reference will remain stable.

## Results

All rows include the 32 generation rejections. Verified requires complete stable correspondence and the independent checks. Joint also checks the instructions and their execution. Net counts repaired seams minus newly failed seams on the original matched addresses, with the independent direction and 3 mm tolerance. Excess is the decrease in summed residual beyond tolerance.

| Primary | Policy | T2 | Verified | Joint | Fixed | Broken | Net | Excess removed (mm) | IoU | Stitch F1 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Emitted | Least | 110 | 76 | 64 | 308 | 19 | 289 | 5422 | .672273 | .614135 |
| | Whole | 109 | 76 | 64 | 228 | 8 | 220 | 4541 | .672830 | .617055 |
| | Local | 109 | 76 | 64 | 306 | 19 | 287 | 5367 | .672358 | .614880 |
| Procedure | Least | 104 | 73 | 58 | 284 | 29 | 255 | 3766 | .672363 | .610480 |
| | Whole | 105 | 73 | 58 | 214 | 17 | 197 | 3583 | .672780 | .615619 |
| | Local | 104 | 73 | 58 | 281 | 29 | 252 | 3757 | .672291 | .612035 |

On Emitted, Local kept some motion on all 82 triggers, using 232 binary solves. On Procedure it kept motion on 99 of 100 triggers in 323 solves. No trial reached the cap or failed the final veto. Each row has 12 cutting failures. Local improved F1 in 18 Emitted cases and reduced it in 13. Whole improved it in 28 and reduced it in 18. Against Whole, Local retained an extra 13.4 net repairs per 100 images [7.96, 19.66] on Emitted and 11.0 [5.93, 16.63] on Procedure. On Procedure the F1 gain over Least was .001555 [−.000943, .004391] and mean IoU fell .000072. Neither order meets the continuation criteria.

Intervals use 10,000 paired resamples of 325 target contour groups, seed 1212. We take differences before rounding. In the paired CSV, delta and interval limits are per-image means multiplied by one million, including for counts and excess in mm.

## What could an ideal selector recover?

Within each primary order, neither alternative changes a single Verified or Joint decision. Between orders, the [Least comparison](../reports/protect_pairs.csv) has five Emitted-only and two Procedure-only verifications. All 58 Procedure Joint passes are among the 64 Emitted passes. Thus even selecting with the correct answer, the union of six intact candidates contains only **78 Verified and 64 Joint**. These are separate bounds for the same 500 attempts. Recombining commands within a drawing, generating new candidates or changing the solver lies outside this result. Stop ranking these six outputs for Joint.

## Reproduction

Use the [8B development inputs](paired8-direction-results.md), the private study root and the sealed [Least](protect-raw-results.md) and [contour group](contact-mixture-results.md) archives. Run the following commands first without flags, then with `--published`, then with `--full` and finally with `--full --published`. On an existing archive use only the two published invocations. Finish selection before grading.

```sh
python -B -m experiments.structure.local_identity "$star" "$val" "$addr"
python -B -m experiments.structure.grade_local_identity "$star" "$val" "$addr" "$refs" f5754463602f7997eddee531a7fd0e773481fc12468ec1196da316bbc05991c7
```

Generate the figure with `python -B paper/plot_local_identity.py`. Check the tables, candidate union and figure with `python -B -m pytest tests/test_local_identity_tables.py`. Only aggregate files are published.
