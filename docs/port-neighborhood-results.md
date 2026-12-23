# More sensitivity to the image did not improve graph selection

[Protocol](port-neighborhood.md) · [Single choices](../reports/port_neighborhood.csv) · [Paired changes](../reports/port_neighborhood_pairs.csv) · [Decision](../reports/port_neighborhood_gate.csv)

We replaced the graph score on the [S73 assemblies](port-assemble-late-results.md) by an image prediction of anonymous panel neighborhood histograms. Star counts each panel's self stitches and stitch multiplicities. Neighborhood also considers which other kinds of panels it touches. Shift changes just the image used to score those histograms. Every method still uses proposals and tie breaking from the correct image. All 500 inputs were retained. No search hit its cap. Across images there were 9,376 distinct within-image graphs after renaming.

| Selection | Graph / 500 | Contour / 500 | Graph / 111 unfamiliar contours | Graph / 42 unfamiliar graphs |
|---|---:|---:|---:|---:|
| S73 | 317 | 185 | 26 | 4 |
| Star | 301 | 170 | 28 | 3 |
| Neighborhood | 303 | 175 | 23 | 0 |
| Shift | 110 | 69 | 6 | 0 |

Neighborhood gained 208 and lost 15 graph hits against Shift. This comparison establishes dependence on the scoring image. Against S73, Neighborhood gained 25 and lost 39 graphs, gained nine and lost 19 contours. It changed 137 graphs. It therefore fails the advancement criterion.

Of 428 reachable graphs, S73 missed 111. The correct graph beat the old choice on 39 of these under Neighborhood. In 14 cases a third graph won. In the other 72 misses the target scored below the old choice. On the 42 unfamiliar graphs, 16 were reachable. Of the 12 misses, only four correct graphs beat the previous choice and all four lost to other candidates. None tied. All four earlier successes also regressed. Distinguish the effects of training prevalence and image evidence before changing the search.

## Exact matching check

The original pairwise graph catalog spent several minutes matching a 32-panel option among 372 named candidates at rank 350. A separate implementation grouped vertices by repeated refinement of weighted adjacency colors and then checked exact graph isomorphism with multiplicities. Equal colors alone do not imply a match. This includes isolated panels, self loops and all parallel stitches. The contour key remained unchanged. Every score and input hash agreed with the first 349 original records, and the reachable graph indicator agreed with S72 on every input. Only after all 500 exact records were sealed did we stop the original process at 350. No reference was used to change a prediction.

## Reproduction

Use the [server setup](port-panel-results.md#replay) and the S71–73 archives. The first command replays the image-only stage. The second builds or verifies the original prefix, including its pilot. The last runs the exact scorer on all 500. To create fresh predictions or exact scores replace the corresponding `--published` command with a `--first` run followed by a run without that flag. Complete the prediction stage before either scoring command.

```bash
"${cpu[@]}" "$s/port_neighborhood.py" "$ft" "$star" "$paired" "$v/features" "$v/../features" --published
"${cpu[@]}" "$s/neighborhood_prefix.py" "$ft" "$star" "$paired" "$refs"
"${cpu[@]}" "$s/neighborhood_exact.py" "$ft" "$star" "$paired" "$refs" --published
```
