# Simultaneous projection of generated stitches

## What the solver knows

The [magnitude intervention](gather-distribution.md) found a large difference between independent and simultaneous feasibility when supplying reference amounts. Here the solver sees the plain image generator's own drawings, partners and the trained head's predictions. Reference rules and correspondence enter only after projection, during independent grading. All 500 development inputs are retained, including four failed generations. We make no edits to curve types, panel membership, seam partners, direction or the median declarations.

The first projection uses [bounded free edges](pair-readout.md). We compare two starting drawings per design. The equality arm projects every predicted stitch as equality. The median arm retains predicted directed gathers with the median declared ratio from the image-conditioned distribution. Both use equality for ease. We replay the stored median projection and independently reproduce the equality projection, then require that each equality step matches its archived counterpart.

## Joint constraints and objective

Let $p$ be the initial generated outline and $q$ the first projection. Solve for a new drawing $x$ under the same 10 mm bound relative to $p$. Both endpoints of every sewn edge move in a way that preserves its chord direction. Its length is an affine variable, and the whole edge scales uniformly from its moved start. The previous implementation's curve support and scale constraints apply. The signed shifts of a shared vertex appear in both adjacent edges, so each panel stays closed. Unstitched straight edges may rotate, with a lower bound on the projected length.

An operation with directed ratio $r$ has signed residual $u=L_a(x)/r-L_b(x)$. Equality uses $r=1$. Any declaration that passed at $q$ remains within its original tolerance. Its constraint is $|u|\leq\max(2.99,|u(q)|)$ mm. For an optional new pass, binary $z=1$ constrains the same residual to 2.99 mm. At $z=0$ the two inequalities relax to upper and lower bounds from independent edge-length intervals. Terms that are constant throughout those intervals need no binary variable.

- **equal_count** and **median_count** maximize how many additional predicted seam relations can pass, starting from their respective drawings.
- **posterior** starts from the median drawing and keeps its passing declarations protected. For each predicted gather, use the ratios at nine midpoint quantiles of its predicted distribution as alternative checks on the same two lengths. Each check contributes one unit, with repeated quantiles combined. An equality contributes nine. Their weighted sum approximates the expected number of satisfied relations. It does not assume independent residuals. This refinement keeps the same declared ratio for the pattern. A higher score can therefore occur without increasing its number of passing median declarations.

Each integer objective pays less than one quarter of a unit in total for L1 vertex movement relative to $q$. This breaks ties toward smaller edits. We use a 256-node limit and accept only an optimal solver status. The final decision checks reconstructed curves. A candidate is discarded on a lost predicted pass, a newly degenerate edge or a new cut failure. Count arms require a strict gain in predicted pass count. The posterior arm requires positive expected gain when recomputed with all 129 ratio values on the resulting lengths. All discarded or limited cases keep the first projection. These guards are blind to reference labels.

## Scoring and audit

Compare predictions under the original fixed correspondence and also rematch the output independently. Verified designs require T2, complete directed reference checks, a clean cut and stable correspondence. We report the subset whose generated graph is also exact. A predicted pass is classified as unmatched, a reference fix, a persisting reference error, a new reference error or an already satisfied reference. A repair can also affect other stitches, so the table for newly passing predictions alone cannot give total independent gain.

The paired intervals use 10,000 resamples of designs. For binary outcomes we also group by the canonical cyclic topology of the reference, including stitch orientation, and flip all signed design differences within each group together. This sensitivity test assumes sign symmetry across groups. It does not correct for repeated evaluation of the development set. A topology absent from the training sample need not be outside the procedural garment library. Raw drawings and all refinement variants use the same failed generations and original matches. IoU and stitch F1 include zeros for failed outputs. Chamfer distance in micrometres uses the valid drawings only. Scaled values and probabilities in the tables use parts per million.

## Reproduction

Use the same development setup as [the distribution experiment](gather-distribution.md), finishing its complete rematch first. Restrict CPU use to one core per process. Use Bash from the repository root with all outputs in private storage under home. We verified the first eight projections again with the numerical solver running a single worker, obtaining byte-identical files. The optional `--prefix` mode of the grader caches finished cases before the final manifest exists. Only the sealed run produces the full tables, and every cached case is checked against its final input hash.

```bash
set -e
d="$OUT/anonymous/full"
r="$d/readout"
u="$r/distribution"
j="$u/protected"
cpu=$(python -B -c 'import os; print(min(os.sched_getaffinity(0)))')
for flag in --first ""; do
  nice -n19 taskset -c "$cpu" python -B scripts/solve_protected_projection.py "$d/plain_pred" "$r/pred" "$u/pred" "$j/solve" $flag
done
for stage in first all; do
  flag=""
  if [ "$stage" = first ]; then flag=--first; fi
  python -B scripts/score_protected_projection.py "$PAIR" "$REF" "$d/plain_pred" "$r/pred" "$d/plain_score" "$r/free" "$u/pred" "$u/grade" "$j/solve" "$j/grade" $flag
  python -B scripts/audit_protected_baselines.py "$PAIR" "$REF" "$d/plain_score" "$r/free" "$j/grade" "$j/baselines/$stage" $flag
  python -B scripts/audit_protected_roles.py "$d/plain_pred" "$r/pred" "$d/plain_score" "$r/free" "$u/pred" "$j/solve" "$j/grade" "$j/roles/$stage" $flag
done
```

## Development results

| Method | Over 3 mm / 8,187 | T2 / 500 | Verified / 500 | Exact and verified | IoU | Stitch F1 | Chamfer, mm |
|---|---:|---:|---:|---:|---:|---:|---:|
| Unmodified drawing | 5,862 | 0 | 0 | 0 | 0.6743 | 0.6631 | 21.542 |
| Equality projection | 2,054 | 81 | 43 | 23 | 0.6703 | 0.6613 | 19.855 |
| Median projection | 1,856 | 99 | 60 | 40 | 0.6731 | 0.6602 | 20.623 |
| Joint equality | 1,529 | 82 | 43 | 23 | 0.6706 | 0.6607 | 19.840 |
| Joint median | 1,454 | 100 | 60 | 40 | 0.6731 | 0.6600 | 20.621 |
| Joint distribution | 1,500 | 100 | 60 | 40 | 0.6731 | 0.6599 | 20.622 |

See the [paired raw baselines](../reports/protected_baselines_summary_500.csv), [full projection table](../reports/protected_summary_500.csv) and [comparisons](../reports/protected_contrasts_500.csv). Unmodified drawings have a floor of zero T2 passes. The active equality comparator is essential for separating general repair benefits from the value of predicted relations.

**Joint optimization.** Joint median reduced violations by 402 relative to the initial median projection. It fixed 407 ordinary operations and harmed 12, and fixed 30 gathers and harmed 23. It added just one T2 pass. The exact same 60 designs verified. Joint equality also added one T2 pass with unchanged verification. Joint distribution gave three fewer gather violations than joint median but 49 more ordinary violations and no difference in verified designs. The posterior solve hit the node cap on 32 designs, which retained the median projection.

**Predicted versus independent success.** Joint median added [1,042 passes under predicted rules](../reports/protected_flow_500.csv). Within that set 478 had no independent match, 427 fixed reference failures, 109 still failed, eight became failures and 20 remained within tolerance. The 402 net reduction includes changes outside this set. The hard guard applies only to predicted passes.

**Equal solver budget.** Relative to joint equality, joint median fixed 188 independently declared gathers and harmed 16, but fixed 48 ordinary seams and harmed 145. The [seam differences](../reports/protected_seams_500.csv) therefore amount to 172 fewer gather violations and 97 more ordinary violations. The IoU difference was 0.002486 (95% design bootstrap interval 0.001347 to 0.003654). The F1 difference was −0.000623 (−0.007447 to 0.005945). The two arms achieved 100 and 82 T2 passes, with 20 gains and two losses. Verification gained 17 designs without losses. All 17 come from just two reference topologies with group counts 11 and six. The [topology sensitivity](../reports/protected_baselines_contrasts_500.csv) gives p = 0.34375 for T2 and 0.5 for verification. On 111 unseen graphs only five initial matches were complete. None verified, and joint median incurred 436 violations versus 408 for joint equality. These observations limit the claim to a reduction in aggregate matched-seam violations on this development cohort.


**Where ordinary seams failed.** The [role audit](../reports/protected_roles_500.csv) groups the original matched operations by their independent declaration and the predicted role, before any edits. Of 7,315 ordinary seams, 187 were assigned a gather. At these addresses joint median introduced 51 failures on ease operations and 40 on equal seams, with no recoveries. The other 7,128 ordinary seams had 48 recoveries and 54 new failures. Thus 91 of the 97 net additional violations occurred at false gather assignments. This partitions outcomes by address. The shared vertices prevent attributing all changes at an address solely to its own rule. Joint distribution also lost 91 net passes at false gathers but lost another 55 at unchanged roles. For joint median, 109 of the 172 net gather gains were on the 112 gathers at the modal ratio.

The [confidence and tolerance experiment](gather-gate.md) checks whether abstaining on uncertain gathers recovers these ordinary seams.

The [boundary audit](boundary-transfer.md) follows the same matched operations through DXF precision, rest mesh sampling, ratio edits and two CPU assembly controls.

The [supervision comparison](measured-distribution.md) keeps this solver and the original generated drawings fixed while replacing both operation heads with predictors trained on measured ratios.
