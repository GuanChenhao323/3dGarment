# S353. Fourteen development designs have unseen external connections

[Question](connectivity-levels.md) · [Contact counts](../reports/connectivity_joint.csv) · [Downstream analysis](connectivity-geometry.md) · [Geometry counts](../reports/connectivity_geometry.csv)

We indexed the 10,000 training patterns at seven nested levels. Vertices of the contact graph denote panels, including isolated panels. The simple external graph connects two different panels if at least one stitch joins them. The next level adds a loop at each panel sewn to itself. The multigraph counts every stitch between each pair, including self stitches. All three allow panel renaming. A self contact records which panel is sewn to itself, without identifying its boundary edges. Signed sewing order then requires consistent cyclic order and direction. Exact contour here checks discrete boundary structure including free slots. It does not compare coordinates.

| Level | Distinct training classes | Targets covered by training /500 | Joint correct /500 | Joint correct /42 | Joint correct /14 |
|---|---:|---:|---:|---:|---:|
| Panel count |34|499|419|24|6|
| Also count external panel pairs |268|498|376|15|4|
| External adjacency |868|486|369|13|3|
| Also locate panels with self stitches |1466|467|359|10|3|
| All multiplicities |1814|458|347|8|3|
| Signed sewing order |2216|438|336|7|2|
| Exact discrete contour |3533|389|211|4|1|

The support test independently reproduced the 42 original unfamiliar multigraph flags case by case. Of those 42, fourteen lack an external graph in training, nineteen have a known external graph but an unfamiliar arrangement of self contacts, and nine first lose support when counting individual stitches. These are the first failed checks. Later differences can coexist. Within the fourteen, one panel count and one further combination of panel and external contact counts were absent from training.

The Joint reader matched three multigraphs in the fourteen and only one exact discrete contour. Among the 116 designs where all five earlier image readers missed the multigraph, Joint had the right panel count on 57 and external adjacency on 17. Of the 30 unfamiliar multigraphs in this subset, these figures were fourteen and four. These failures precede coordinate solving. A graph absent from the observed training set can still belong to the same procedural design library.

## From topology to executed instructions

![Contact novelty and independent checks](../paper/contact_support.svg)

On the same Joint layouts the AA policy [used predicted counts for drawing and projection](joint-command-drawings-results.md). These differ from the structural reader's own emitted commands. In the fourteen external cases the final drawing satisfied its own instructions on eleven, yet only one had complete initial correspondence. None passed T2 or independent verification. No other evaluated S349 or S351 arm passed jointly on any of these fourteen. All figures count failed attempts.

Within the 42, AA's one joint pass occurred among the nineteen designs with an unfamiliar arrangement of self contacts. It had an exact discrete contour. The one pass in this stratum was already present on the unprojected A drawing, which also had only one complete correspondence. The projected AA and initial A share that correspondence. This single example cannot establish a benefit of projection. On the nine multiplicity cases AA satisfied its own instructions on eight. None of their generated plans had the right multigraph.

Across all 500 images every one of AA's 102 joint passes had the right multigraph, 100 had the right signed sewing order and 74 had the exact discrete contour. The geometry protocol and the cyclic discrete check answer different questions. We keep their separate outcomes and their intersection. The comparison is exploratory on the existing cohort.

## Reproduction

Use the private [S349](joint-command-drawings-results.md#reproduction) and [S351](joint-initial-cut-results.md#reproduction) outputs and the S335 grade. The first module builds the registry anew from the private training manifest. The second reuses the archived results with input digests checked before every join.

```bash
set -e
for flag in "" "--full" "--full --published"; do
  python -m experiments.structure.connectivity_levels "$star" "$paired" "$refs" $flag
done
for flag in "" "--published" "--full" "--full --published"; do
  python -m experiments.structure.connectivity_geometry "$star" $flag
done
python -m pytest -q tests/test_connectivity*.py
python scripts/plot_contact_support.py --check
```

The first implementation 95c10f3f produced 40c8d07e and ece63ace. The linked analysis 797e5f24 produced 96939fda and 828298e7. Both complete runs were numerically replayed. The published totals for IoU, stitch F1 and Chamfer are sums in millionths, millionths and micrometres respectively. The S352 proposal experiment has its own sealed evaluation.
