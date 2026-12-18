# Which generated drawings can carry the correct instructions?

[Shared drawing study](role-drawing-results.md) · [Capacity protocol](role-capacity.md) · [Length bounds](../scripts/role_capacity.py) · [Daily record](../reports/daily/2026-12-19.md)

The Program reader recovered all instructions on 98 of 500 development designs. We found that **16 of these 98 had no solution in the original projection model within 10 mm**, even for a solver given the independently declared instructions. For the other 82, the original solver already satisfied the emitted instructions. Two designs failed cutting and one lost three stitch matches after projection. This left 79 joint successes.

![Structure, matching and minimum motion in generated patterns](../paper/role_capacity.svg)

## What the graph predicts

Each policy used the same raw Latent drawing generated from the image. An anonymous panel multigraph retains panel incidence, loops and multiplicities. The exact signed contour also includes cyclic boundary order, free edges and stitch flips. Neither test compares actual coordinates. Geometric correspondence uses outline distance to match panels and then edges. It compares unordered pairs of matched edges, so a complete match can occur despite a different boundary graph.

Among 319 designs without complete correspondence, 181 already differed in panel multigraph, 77 had a correct multigraph but a different contour, and 61 had an exact contour. These disjoint strata concern **whether a prediction matched its own target**. The separate set of 42 inputs whose target graph never occurred in training had zero complete correspondences. It cuts across those strata.

| Program and controls | Different graph | Correct graph only | Exact signed contour | All |
|---|---:|---:|---:|---:|
| Designs |181|140|179|500|
| All stitches matched |0|63|118|181|
| Program joint |0|29|50|79|
| Measured joint |0|14|35|49|
| Mode joint |0|27|48|75|
| Shift joint |0|29|45|74|
| Separate joint |0|9|42|51|
| Equal joint |0|9|26|35|

The 30 paired gains in joint success over Measured split evenly between correct graphs with different contours and exact contours. Program gained two over Mode in each group. Neither control gained a joint success on an image where Program failed. Of the 29 successes with different contours, 28 retained sewn edge order and flips. The other one shows why reporting structural fidelity separately matters.

[All stages and denominators](../reports/capacity_funnel.csv) · [Paired changes](../reports/capacity_pairs.csv)

## Which constraint fails?

For each of the 181 complete matches we solved a linear program minimizing the maximum L1 vertex motion. A shared endpoint has one variable across all incident edges. Each sewn edge retains its chord direction and scales its curve with its chord. Unsewn straight edges can turn. Motion bounds include curve support. We imposed the directed 3 mm constraints for the transferred reference. We then added the model's constraints on the same edges for every fully recovered instruction set. This second step matters because two nearby ratios can disagree once applied to a new edge length.

We reconstructed each witness and checked actual curve lengths and vertex displacements to 0.00001 mm. This tests a specific family of edits. A solution above 10 mm leaves open other degrees of freedom such as changing curvature. Conversely, a witness within 10 mm need not pass cutting, T2 or geometric rematching.

* **75 exceeded the budget.** Of those, 50 were excluded even by individual endpoint bounds. Six more failed under the solver's fixed directions and curve limits. Nineteen required solving for shared vertices and closure to show the budget shortfall. Among 103 individually blocked stitches, 69 were gathers, 22 equalities and 12 ease intervals. Stitch counts are correlated within a design.
* **24 had a feasible reference and an incorrect Program instruction set.** Three missed one instruction and 21 missed several. Sixteen had an amount error, ten a type error and three a donor error. A design may contain several kinds of errors. Mode and Measured recovered none of these 24 in full. Separate recovered three.
* **82 passed the instruction check and admitted a simultaneous witness.** The predicted constraints excluded no further design among correct instruction sets with feasible references. This empirical observation applies to these generated drawings. Previous [incompatible requests](ratio-set-coverage.md) used other drawings and did not require full instruction agreement.

The first two categories are ordered. Fifty-nine of the 75 blocked designs also missed at least one instruction. Improving their geometry alone would still leave an instruction error on the frozen mapping. With the same drawings and reader, the set of 16 blocked designs with correct instructions is the important group for a construction intervention.

[Bounds by group](../reports/capacity_limits.csv) · [Instruction errors](../reports/capacity_errors.csv). The fields “fits” and “feasible” refer to numerical feasibility. The column “executed” requires the complete instruction set to be correct as well as satisfied.

## Construction under a shared motion limit

[Protocol](reserve-motion.md) · [Predict](../scripts/reserve_motion.py) · [Regrade](../scripts/grade_reserved_motion.py) · [Summarize](../scripts/summarize_reserved_motion.py) · [Trace the original failures](../scripts/trace_reserved_motion.py)

The original cap is 10 mm. In a separate development comparison we allowed 30 mm in total. The choice was informed by the 16 original cases with correct instructions outside the radius. Seven required between 10 and 20 mm and a further five required between 20 and 30 mm. These minimum radii apply to a single projection with its original edge restrictions. A second projection can recompute the edge domains.

We tested six instruction sources on the same 500 drawings. The original output stays in place whenever it satisfies its own requests. Otherwise Direct tries the same objective with 30 mm available. Staged uses that trial displacement field to construct an intermediate drawing. For each panel with peak supported L1 motion R above 10 mm, it applies the fraction (R − 10)/R of the field, including its changes to curved edges. A panel with R = 25 mm moves by at most 15 mm in this first step. A panel with R = 8 mm stays put. The usual 10 mm projection runs from this intermediate drawing. Both policies retain the original output when a candidate fails the safety or execution checks.

The independent checker uses the same original correspondence for both schedules and rematches each final result. The larger budget does not enter the reserved 2,000-design comparison. This is an exploratory comparison on development images. In particular, a policy which retains every prior output satisfying its own requests cannot lose an existing joint success under the fixed correspondence. It can still lose independent verification by executing a wrong request.

## Reproduction

Use the [one-thread setup](boundary-role-results.md#replay) and sealed [shared drawings and grades](role-drawing-results.md#replay). No new data are needed. Store the private solutions and evaluation proofs under the same study directory. Generate the complete motion archive before scoring. The motion generator reads only the drawings and predicted instructions.

```bash
twice scripts/role_capacity.py "$star" "$paired" "$refs"
twice scripts/reserve_motion.py "$star"
twice scripts/grade_reserved_motion.py "$star" "$paired" "$refs"
"${cpu[@]}" scripts/summarize_reserved_motion.py "$star"
"${cpu[@]}" scripts/trace_reserved_motion.py "$star"
```

On a completed study the following commands repeat the capacity analysis, regenerate the motion schedules, check the 500 evaluation records against their parent digests, repeat the 16 pilot evaluations, rebuild the summary tables and check the public figure.

```bash
"${cpu[@]}" scripts/role_capacity.py "$star" "$paired" "$refs" --published
"${cpu[@]}" scripts/reserve_motion.py "$star" --replay
"${cpu[@]}" scripts/grade_reserved_motion.py "$star" "$paired" "$refs" --verify
"${cpu[@]}" scripts/summarize_reserved_motion.py "$star" --published
"${cpu[@]}" scripts/trace_reserved_motion.py "$star" --published
"${cpu[@]}" scripts/plot_role_capacity.py
git diff --exit-code -- paper/role_capacity.svg
```
