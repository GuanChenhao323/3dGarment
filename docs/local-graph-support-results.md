# S337. Two further graphs can be assembled from existing local choices

[Registered question](local-graph-support.md) · [Counts](../reports/local_graph_support.csv) · [Implementation](../experiments/structure/local_graph_support.py)

The panel multigraph here and in S335–336 includes isolated panels. Each self stitch contributes two to panel degree and one to the multiplicity on its own panel pair. We replayed 2,500 programs with 277 slots each. They all compiled to their original actions. An exact match of the incidence graph ignores boundary order, flip flags, numeric commands and coordinates.

| Development population | Present in five | Excluded by counts | Further exclusions during exact cover | Additional graphs found | Unresolved |
|---|---:|---:|---:|---:|---:|
| All 500 | 384 | 110 | 4 | 2 | 0 |
| Unfamiliar contours 111 | 52 | 57 | 2 | 0 | 0 |
| Unfamiliar graphs 42 | 12 | 30 | 0 | 0 | 0 |

Each slot can select any of its five proposed options, including omission when proposed. A panel option contributes one occurrence of its sewn degree. A pair option contributes one occurrence of its seam multiplicity. Each type of omission also has a required count. When a category is required as often as it is available, every slot offering it must supply it. Once all occurrences are forced, other slots must drop that category. The counts column lists contradictions established by these necessary conditions alone.

For surviving designs, branch on the shortest unresolved list. A required boundary port must be available on the other side of the panel-to-bundle assignment. Two fixed bundles cannot consume the same port. For the same degree or multiplicity and occupied ports on the same slot, retaining a shorter panel or one bundle representative preserves graph feasibility. This uses the checked bound on simultaneous open stitches by total reference stitches. Each surviving full assignment must compile under the original action limit. We compared its incidence graph independently up to panel renaming. The search visited 9,594 nodes in total and at most 7,663 per design with no cap reached.

Even a target-assisted choice over this space reaches only 386 of 500. Both additional designs have familiar contours. All 30 missing unfamiliar graphs already contradict local count availability. Future work must change what is proposed locally or how it is represented. This does not show that the full learned vocabulary is inadequate. The [earlier ordered search](ordered-dictionary-results.md) covered all 42 unfamiliar structures with the complete vocabulary.

## Reproduction

Use the private S335 scoring archive, the same paired development split and the original regional bank. With the environment from [S336](graph-confidence-results.md#reproduction), run the following steps. Code revision 6c650b5c. Full receipt starts with dbc92c21.

```bash
python -m experiments.structure.local_graph_support "$star" "$paired" "$refs"
python -m experiments.structure.local_graph_support "$star" "$paired" "$refs" --published
python -m experiments.structure.local_graph_support "$star" "$paired" "$refs" --full
python -m experiments.structure.local_graph_support "$star" "$paired" "$refs" --full --published
python -B -m pytest -p no:cacheprovider -q tests/test_local_graph_support*.py
```
