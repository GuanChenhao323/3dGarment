# What can be assembled from connected panel groups?

[Protocol](fragment-cover.md) · [Enumeration and witness check](../scripts/fragment_cover.py) · [Coverage analysis](../scripts/measure_fragment_cover.py) · [Counts](../reports/piececover_support.csv) · [Paired retrieval](../reports/piececover_retrieval.csv)

**The four-stitch interface excluded 28 of the 36 novel structures whose complete panel roles existed in the training library.** Increasing the width to eleven recovers all 36 in a reference-assisted assembly. Holding the original nearest 64 fixed leaves only ten possible. The remaining question is whether a fixed-size list can retain more of these pieces when the target program is hidden.

![Exact coverage by stitch cap and panel information on 42 novel multigraphs](../paper/fragment_cover.svg)

## What the experiment permits

Each vertex represents a whole panel. Parallel stitches are counted separately and every self stitch stays within its panel. A piece is a connected induced subset with at most four stitches to the rest of its source. Free slots remain on the cyclic boundary. Each cut leaves a port at the original edge with its flip. Under role matching it also retains the operation and which side provides excess material. Equalities have no direction. Panel names and starting vertices can change. Panel reversal, splitting a panel and deleting an internal stitch are forbidden.

We allow a reference to pick the pieces and join exposed ports. Two identical copies can come from one training pattern. A successful partition shows that the structure is available in this grammar. It gives no prediction accuracy, amount guarantee or geometric correspondence. A negative result excludes every partition under these restrictions.

## Why the search is exhaustive

Start each piece at its smallest panel index and exclude lower indices. For every neighboring panel, branch on including or excluding it. Charge each crossing stitch when both of its endpoints have been decided. The charge never decreases, so a branch above four cannot work. Every connected subset has a unique sequence of these decisions for a fixed frontier ordering.

A root and two operations, advancing around the panel and following an internal stitch, determine the traversal of a connected piece. Record the successor, partner or exposed status, flip and optionally the directed role. Minimize this record over all exposed roots or over an invariant color class if closed. Equality of records gives a bijection of the edge slots. The training index keeps the sources of every matching record. The index only needs records that occur on the query side because this is a reference-assisted bound.

For each connected target component, choose a piece covering the least uncovered panel and repeat on the remaining panels. Memoizing the remaining set yields the exact minimum piece count. We reconstruct every positive witness from its actual source slots, check its internal edges, and use the reference for joins between pieces. A separate cyclic matcher checks the reconstruction. Unit tests compare enumeration and minimum cover against exhaustive small cases. For disconnected designs, each component must pass the stated piece limit.

## Four exposed stitches per piece

A column gives the number of designs that could be assembled under that limit. Each design may use different sources in each column. The last column removes the number-of-pieces limit, keeping at most four exposed stitches per piece.

| Population | Donor pool | Required record | Intact components | Up to two | Any number |
|---|---|---|---:|---:|---:|
| 500 | All | Boundary | 392 | 442 | 445 |
| 500 | All | Roles | 314 | 356 | 379 |
| 111 | All | Boundary | 3 | 53 | 56 |
| 111 | All | Roles | 1 | 18 | 29 |
| 42 | All | Boundary | 0 | 19 | 20 |
| 42 | All | Roles | 0 | 5 | 8 |
| 42 | Nearest 32 | Roles | 0 | 0 | 0 |
| 42 | Nearest 64 | Roles | 0 | 0 | 1 |
| 42 | Shifted 64 | Roles | 0 | 0 | 0 |

The intact and two-piece boundary counts agree with the [previous component analysis](connected-panels.md) on the full and 111-image splits. The new source test permits a disconnected complement. The 42 multigraphs were absent from training and are nested inside the 111 unseen signed contours.

The full library adds only three exact role hits on the 42 when allowing more than two pieces per component. This falls below the five-design threshold. With the actual image's nearest 64 examples, 13 could recover the complete boundary, compared to two with the shifted list. Adding roles reduced the corresponding counts to one and zero. The [earlier join study](connected-readers-results.md) used the nearest 32 with different cut and name constraints. Here we have eliminated the list budget for assemblies and any requirement to match names. We still cannot reconstruct any of the 42 role-labelled boundaries from those 32 with four external stitches per piece.

## Removing the port cap

[Unrestricted test](panel-port-limit.md) · [Implementation](../scripts/check_panel_port_limit.py) · [Breakdown](../reports/unboundpanel_counts.csv) · [Singleton widths](../reports/unboundpanel_caps.csv)

When any number of stitches may leave a piece, we can test coverage exactly by looking at individual panels. Cutting all inter-panel stitches in a successful assembly must give available individual panels. Conversely, take one matching source panel per target and reconnect using the target's assignment. Each directed port already specifies the required role. Self stitches remain inside each panel. This argument uses the freedom to repeat a source and the absence of a numerical compatibility constraint.

| Population | Pool | All boundary slots | Also types | Also direction | Missing panels with roles |
|---|---|---:|---:|---:|---:|
| 500 | All | 496 | 483 | 478 | 50 of 5,095 |
| 111 | All | 107 | 97 | 93 | 43 of 1,710 |
| 42 | All | 40 | 37 | 36 | 14 of 828 |
| 42 | Nearest 32 | 21 | 6 | 3 | 161 of 828 |
| 42 | Nearest 64 | 31 | 14 | 10 | 113 of 828 |
| 42 | Shifted 64 | 3 | 1 | 1 | 490 of 828 |

The first three count columns require every panel in a design to be available. The final column instead counts individual missing panels. In the full library, two novel designs lack a boundary record. Three more lose at least one panel after requiring types, and one more after requiring donor directions. Fourteen missing panels across these six designs preclude any exact assembly by copying whole panel records.

Of 34 failures with four exposed stitches on the 42, 28 become possible when removing the cap. In each of those 28 designs, at least one target panel could not occur in *any* supported connected piece at width four. None failed solely because the available pieces overlapped. With the actual nearest 64, removing the cap raises coverage from one to ten. The other 32 all lack a role-labelled panel. Wider interfaces can help only where the needed panel records are available.

## Minimum required width

[Plan](minimum-panel-ports.md) · [Search](../scripts/find_minimum_panel_ports.py) · [Cumulative counts](../reports/minports_curve.csv)

For the 28 additional full-bank designs and nine additional nearest-64 designs, search for the smallest possible maximum number of exposed stitches per piece. All eight original full-bank hits and the one nearest-64 hit are reported as needing **at most** four. The six and 32 impossible cases stay in the denominator.

Choose a remaining panel of maximum inter-panel degree. Enumerate connected pieces that contain it. A valid piece must embed into a training pattern. Starting at a matched panel edge, the cyclic successor and internal partner determine the candidate map. We check the full induced fragment including exposed slots. If a partial piece cannot embed then no larger piece containing it can embed, since deleting whole panels from a witness would give a witness for the partial piece. An incompatible two-panel restriction forces all stitches between those two panels to leave the piece. When the accumulated forced count exceeds the cap, stop exploring that branch. After selecting a valid piece recurse on the uncovered panels. If their degrees are all within budget, individual panels suffice.

Feasibility is monotone in the cap. We independently rejected four for every new case and tested the adjacent caps at each minimum. Reconstructed witnesses passed the cyclic test. The small-graph test compares this method with direct subset enumeration. The pilot repeated the first two additional cases from each pool.

| Max exposed stitches per piece | 4 | 5 | 6 | 7 | 8 | 9 | 10 | 11 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| All 10,000 sources | 8 | 13 | 15 | 15 | 22 | 29 | 35 | 36 |
| Nearest 64 | 1 | 2 | 3 | 4 | 5 | 6 | 10 | 10 |

At eight exposed stitches the full library can first cover at least half the 42. Eleven suffices for every design reachable by copying these pieces. In contrast, ten already exhausts what the original nearest 64 can supply. Wider cuts alone cannot yield another success in that pool.

## Fixed-budget retrieval

[Registration](fragment-retrieval.md) · [Selection and scoring](../scripts/retrieve_fragment_panels.py) · [All counts](../reports/piecechoice_counts.csv) · [Paired differences](../reports/piecechoice_paired.csv)

We use the idea of complementary examples from [Gupta et al.](https://aclanthology.org/2023.findings-emnlp.930/) with a panel-specific objective. The image chooses a ranked pool of 512 training programs. Keep the first 32. For each distinct panel record, sum floor(65,536 / rank) over training designs containing the record in that pool. Add the design with the largest total weight of previously uncovered records, breaking ties by visual rank, until the list contains 64 designs. Boundary uses the cyclic geometry slots without roles. Role includes types and directed sides. Stride fills the last 32 positions from every fifteenth neighbor after rank 32. Shift uses the Role list for the image 250 positions away. We sealed the lists before comparing them with the reference designs.

| Source list | All panel roles / 500 | Intact boundary / 500 | All panel roles / 111 | All panel roles / 42 | Missing role panels / 828 |
|---|---:|---:|---:|---:|---:|
| Nearest | 349 | 316 | 40 | 10 | 113 |
| Stride | 327 | 307 | 31 | 8 | 124 |
| Boundary | 329 | 299 | 33 | 8 | 124 |
| Role | 367 | 303 | 39 | 11 | 92 |
| Shift | 96 | 43 | 1 | 0 | 376 |
| All 512 candidates | 441 | 351 | 68 | 26 | 39 |

Only the last row uses more than 64 designs. Intact boundary requires one training design to provide the entire structure. The earlier intact *component* test may use a different source for each disconnected component. All-panel role availability is the unrestricted-width test with reference assembly.

**Retain Nearest.** On the novel 42, Role recovered three and lost two, below the required net five. On all 500, it gained 24 role covers and lost six, but dropped 13 intact boundary hits net, beyond the allowed five. Fewer missing panels can still leave at least one indispensable piece absent. Even using all 512 candidates, ten of the 36 possible novel programs are out of reach. Future tests should separate the source of an edge's role from the source of its panel shape and require both a blind choice of partners and independent evaluation.

## Reproduction

Use the [connected donor setup](connected-donors-results.md#reproduction), the [sealed Sum verdicts](joint-command-choice-results.md) and their frozen 500 development rows. The shell function `twice` calls the script with `--first` on the pilot and again with no flag on the full set. The first two studies use ranks 1–8 and 113–120 for the pilot. Source signatures are indexed from all 10,000 training programs, grouped into 5,539 distinct serialized role records. The minimum-width study checks its own selected pilot internally before doing the full analysis.

```bash
twice scripts/measure_fragment_cover.py "$star" "$paired" "$refs"
twice scripts/check_panel_port_limit.py "$star" "$paired" "$refs"
nice -n19 "$py" -B scripts/find_minimum_panel_ports.py "$star" "$paired" "$refs"
twice scripts/retrieve_fragment_panels.py "$star" "$paired" "$refs" "$features"
twice scripts/retrieve_fragment_panels.py "$star" "$paired" "$refs" "$features" --evaluate
"$py" -B scripts/plot_fragment_cover.py
"$py" -B -m pytest -q -p no:cacheprovider tests/test_fragment_cover.py tests/test_panel_port_limit.py tests/test_minimum_panel_ports.py tests/test_retrieve_fragment_panels.py
```

To check existing results, use one full invocation of each study with `--published`. The first three full receipts begin with 65b4b6c0, 293c1022 and 49605f5b. In the minimum width table, the entry at four is cumulative. In the bounded support table, pieces sums the minimum number over covered designs. Each pool is allowed to choose from its own source records. The minimum-width conclusions apply to this exact grammar, including flip orientation and unrestricted reuse.

The [whole-panel follow-up](panel-role-projection-results.md) tests whether compatible training roles help when the image model supplies its own outlines and stitch partners.
