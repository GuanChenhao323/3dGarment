# What joint selection can recover on generated structures

[Training and inference](boundary-transitions.md) · [Fixed-structure upper bounds](cross-structure-menus.md) · [Training code](../experiments/structure/boundary_transitions.py) · [Exact inference](../experiments/structure/evaluate_transitions.py)

**A locally predictive transition did not improve complete generated programs.** The primary Typed comparison gained five and lost six whole sets of directed operations on 500 development designs. This is −0.2 percentage points, with a paired 95% interval of −1.52 to +1.09 resampling the 325 contour groups. Complete instructions at 3 mm gained one and lost three. The Directed planner gave six gains and seven losses on directions. The [advance criterion](../reports/transition_gate.csv) failed.

## Local dependence versus joint decisions

A seam supplies one state to each panel. For example, a sleeve donor at a gather becomes a receiver state when viewed from its cuff. Consecutive sewn edges of the same panel can teach the model that certain combinations of states tend to go together, even across different panel names. The two states can be separated by free edges. We learned one ordered transition table per gap class. In 10,000 training examples there were 435,680 cross-bundle transitions and 86,395 ambiguous bundle decisions. Their regularized mean conditional negative log likelihood decreased from 0.67849 to 0.43678. These scores were measured with the true neighboring operations known at training time.

At test time the graph and each vector's median numerical values came from the frozen image generator. The first two image-ranked vectors per bundle gave binary variables or singletons. Joint retained cycles and performed exact maximization. The largest number of remaining neighbors at elimination was three. No inference timed out. Graphs with up to eight binary variables were also checked by enumeration. Once used a simultaneous update with the initial predicted neighbors. Neither received any validation declarations. Shift and Frequency generated their own two-vector lists on the same structures.

| Reader on 500 designs | Typed types | Typed directions | Typed full | Directed types | Directed directions | Directed full |
|---|---:|---:|---:|---:|---:|---:|
| Original first choice | 212 | 199 | 113 | 207 | 197 | 107 |
| Once | 213 | 200 | 113 | 208 | 197 | 108 |
| Joint | 211 | 198 | 111 | 206 | 196 | 107 |
| Frequency | 160 | 151 | 106 | 163 | 157 | 102 |
| Frequency joint | 157 | 146 | 94 | 160 | 151 | 93 |
| Shift | 144 | 126 | 98 | 130 | 113 | 90 |
| Shift joint | 145 | 122 | 97 | 133 | 110 | 92 |

The instruction columns require one signed cyclic correspondence across every stitch. Joint changed 372 bundle decisions on 129 Typed images. On the 111 unfamiliar contours, it retained the same seven correct directed programs without adding one. Directed gained one net directed program on this subset, from seven to eight. Neither planner recovered a whole directed program on any of the 42 novel graphs. [All outcomes](../reports/transition_counts.csv) · [Paired comparisons](../reports/transition_pairs.csv)

## Where the missing programs went

The following numbers give a reference permission to choose the best structure within each row and then select the best allowed vector separately for each bundle. They bound different decisions. The reference cannot change any masks, partners or flips within a proposal. We constrained the exact dictionary search to one mask per present panel and one bundle per selected pair. A signed match uses all these panels because their counts agree, and every occupied port forces its unique bundle. Each solution was recompiled and checked. An unrestricted structure permits a new assembly drawn from the full training vocabulary. All conditions retain the fitted median amounts.

| Structure choices on 42 novel designs | Signed order | Directed roles with Typed top two | Directed roles with Directed top two | Directed roles with all vectors | Full with all vectors |
|---|---:|---:|---:|---:|---:|
| Typed first proposal | 4 | 0 | — | 3 | 0 |
| Directed first proposal | 6 | — | 0 | 4 | 0 |
| One of four first proposals | 8 | 1 | 1 | 6 | 0 |
| Unrestricted structure | 42 | 24 | 26 | 39 | 3 |

Dashes indicate unreported combinations. On the full 500, opening every vector on Typed's first proposal raised the direction ceiling from 245 to 283 and complete programs from 121 to 124. Opening both the structure to the four proposals and the vectors raised these ceilings to 319 and 129. Within the 111 unfamiliar contours these last two counts were 34 and three.

For Directed on the 42, relative to its own first proposal and two-vector menu, 25 required a different structure and could keep the two-vector policy. Three required more labels and could keep the structure. One allowed either intervention. Ten required both and three remained impossible. This partition compares with the full vocabulary and changes no image logits. It does not establish that the correct assembly is visually identifiable.

The four realized proposals with all labels cover only six of the 39 expressible directed programs. This fails the prespecified half-coverage check. **Return to structural generation.** Changes to instruction ranking on these plans cannot solve the missing-structure problem. The fixed-median ceiling separately calls for continuous amount prediction. The experiment stops before drawing, geometric verification and simulation. [Coverage](../reports/structuremenu_counts.csv) · [Failure partition](../reports/structuremenu_partition.csv) · [Search](../experiments/structure/cross_structure_menus.py)

## Replay

Use the private server environment and six-element `args` from [the image study](heldout-choice-replay.md#commands-on-the-research-server). First reproduce the [recurring planner archive](recurring-structures-results.md#replay-on-the-research-server). On a fresh prepared workspace run the generation, grading and cross checks in that order, each with `--first` then without that flag or `--published`. On existing outputs replay with

```bash
s=experiments/structure
"${cpu[@]}" "$s/boundary_transitions.py" "${args[1]}" "$star" "$paired" --first
"${cpu[@]}" "$s/boundary_transitions.py" "${args[1]}" "$star" "$paired"
"${cpu[@]}" "$s/evaluate_transitions.py" "${args[@]}" execute --published
"${cpu[@]}" "$s/evaluate_transitions.py" "${args[@]}" grade --refs "$refs" --published
"${cpu[@]}" "$s/cross_structure_menus.py" "${args[@]}" "$refs" --published
```

Training, blind selection, grading and diagnostic receipts start with `419a79e8`, `207e947e`, `3f4dad21` and `0618e6aa`. Only aggregate results leave the research server.
