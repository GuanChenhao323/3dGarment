# Could different stitches rescue the generated contours?

We ask whether the existing free panels have room for the target seams even if the generator were allowed to replace every pointer. This is a reference-assisted diagnostic on frozen drawings. None of the reassigned programs enters the model's evaluation.

[PatternGSL](https://arxiv.org/html/2606.24564v1) represents panel boundaries, seam curves and explicit stitch correspondences. [SewFusion](https://arxiv.org/abs/2609.23548) separates topology generation and panel-level continuous geometry. These papers motivate testing where the two decisions constrain each other. We use the reference program to ask how much freedom to change incidence is left after generating coordinates. This extends the [fixed-assignment capacity check](edge-capacity.md) to arbitrary panel assignments with explicit length and boundary-order constraints.

## Necessary conditions

Each reference panel with sewn edges must map to one distinct generated panel. We allow unused generated panels and unconstrained free edges. A target stitch consumes two distinct generated edges, even for a self-seam. The predicted stitch count, occupied edges, partners, flips and numerical requests may all change. The reference supplies every type, side and amount. The test permits no splitting, merging or adding panels or edges.

1. **Capacity.** Compare the number of generated panels to the number of sewn target panels. Sort generated edge counts and target sewn endpoint counts in descending order. The former must dominate the latter at every rank. If a rank fails, there are too few panels with sufficient capacity for that prefix.
2. **Reach.** Each vertex can move up to 10 mm in L1, keeping world-space Bézier controls fixed and pinning endpoints of arcs. The [edge interval routine](../scripts/seam_reach.py) gives an outer bound on attainable lengths. For a reference gather t and generated length intervals [a,A] and [b,B], the smallest relaxed error is max(0, a/t − B, b − A/t). Equality sets t to 1. Ease with cap c uses max(0, a/(1+c) − B, b − A). Discard pairs above 3.00001 mm. At this stage shared vertices can take inconsistent values on incident edges.
3. **Order.** Preserve cyclic order of the sewn endpoints of each panel. Free edges can occur between them. Changing the starting edge is allowed. Traversing the boundary backwards is excluded. The unrestricted control allows arbitrary permutations.
4. **Fixed panels.** Repeat the cyclic test keeping the geometric panel correspondence. Edge addresses remain free. A separate geometry-map control fixes both panel and edge correspondence from the evaluator, and imposes no extra cyclic test.

The [search](../scripts/contour_domains.py) retains possible generated slots per reference endpoint. For each possible host panel, anchor the most constrained endpoint at each legal slot in turn and unwrap its successors. Greedily selecting the earliest feasible slots builds an earliest prefix. A reverse sweep finds the latest feasible suffix. A candidate between that prefix and suffix is supported by a complete embedding on that panel. Take the union over anchors. In the unrestricted control we instead require a bipartite injection on the panel.

Alternate these filters with host matching, forced single-panel exclusions and pairwise length support. Branch on a remaining endpoint with fewest choices, using lexical order. Stop at the first assignment or after 96 nodes per test per design. A failed exhaustive search excludes the whole relaxed domain. A timeout leaves it unresolved. The three searches run separately. A more restricted search can find an assignment while a broader one reaches its node budget. Counts below report each run directly. Every reported assignment is checked for injectivity, order where applicable and individual reach. [Tests](../tests/test_contour_domains.py) compare cyclic support and small complete searches against enumeration.

## Shared coordinates and rematching

We [replay](../scripts/replay_contour_domains.py) the first assignment returned by each ordered search and the unique geometry-map proposal when all endpoints and intervals pass. Domain witnesses are chosen without optimizing geometric similarity. We check a shared-vertex linear relaxation and recompute dual lower bounds. Where exclusion fails, we search for coordinates and remeasure actual curve lengths, movement and pinned vertices. A positive coordinate witness satisfies every assigned directed requirement within 3 mm. We check the cuts separately and rematch geometrically from scratch. The last column below requires no cut failures, complete rematching and every rematched directed residual within 3 mm. Rematching may transfer different declarations. The tables also count identical requests. The diagnostic omits the primary T2 evaluation and simulation. An exclusion here concerns one assignment only.

## Paired 8B pilot

The [eight inputs](../reports/contour_domains_first.csv) include two rejected streams in each arm. Each arm has one complete initial pairing. Of the six parsed drawings per arm, one has too few panels and five have capacity. The two additional drawings from [prefix recovery](gather-bands.md) fall short by panel count and by edge count respectively in each arm. They add no capacity.

| Arm | Cyclic assignments | Cyclic exclusions | Joint exclusions on chosen assignments | Coordinate witnesses | Pass cuts and rematch |
|---|---:|---:|---:|---:|---:|
| Geometry | 2 | 3 | 0 | 2 | 0 |
| Program | 3 | 2 | 2 | 1 | 0 |

Both ordered searches give these [same totals](../reports/contour_replay_first.csv). All three coordinate witnesses pass cut checks but none has complete geometric correspondence after rematching. The geometry-map control passes the interval screen on zero geometry drawings and one program drawing. That program assignment fails the joint relaxation. These eight inputs helped develop the test. The [full 500-input comparison](paired-stitch-reach-results.md) now includes T2 and stable correspondence for fixed-map reassignments on originally incomplete drawings.

## Anonymous image model on 388 development inputs

We use the original learned closure on ranks 113–500 from the [role archive](role-amount.md). [Counts](../reports/contour_domains_image.csv) include all 17 failed plans. The 76 unseen topologies are absent from the training topology set. That condition does not establish absence from the drafting library.

| Outcome | All | Seen | Unseen |
|---|---:|---:|---:|
| Rejected | 17 | 10 | 7 |
| Too few panels | 106 | 70 | 36 |
| Enough panels but insufficient slots | 24 | 16 | 8 |
| Enough capacity | 241 | 216 | 25 |
| Cyclic assignment found | 175 | 166 | 9 |
| Cyclic assignment excluded | 62 | 47 | 15 |
| Cyclic search unresolved | 4 | 3 | 1 |
| Fixed panels and cyclic assignment found | 139 | 137 | 2 |
| Geometry map supplies every endpoint | 172 | 166 | 6 |
| Geometry map also passes individual reach | 101 | 100 | 1 |
| Original links completely matched | 120 | 119 | 1 |

The first four rows partition the inputs. The next three partition those with enough capacity. On unseen topology, 44 of 69 valid drawings lack the panel or edge counts to support the target. Among the 25 remaining, only ten escape exclusion under the cyclic relaxation, including one unresolved. Seven assignments require changing the panel map in the sense that search succeeded with arbitrary panels and excluded every assignment on the fixed panels. Allowing arbitrary endpoint permutations gives five exclusions, one found assignment and 19 searches reaching the node cap on these 25. Those 19 include cases already resolved by the ordered search. We do not compare raw search success rates across different search spaces as if both were exhaustive.

### From length intervals to recovered geometry

The [coordinate replay](../reports/contour_replay_image.csv) keeps the same 388 inputs. All counts beyond the eligible column concern only the selected proposals.

| Proposal | Eligible | Joint exclusion | Unresolved | Coordinates | Pass cuts | Complete after rematch | Pass cuts and directed rematch | Of these, originally incomplete |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Geometry map | 101 | 0 | 0 | 101 | 96 | 96 | 93 | 3 |
| Fixed panels, cyclic | 139 | 33 | 7 | 99 | 92 | 12 | 12 | 0 |
| Arbitrary panels, cyclic | 175 | 50 | 15 | 110 | 98 | 12 | 12 | 0 |

Of 175 cyclic assignments, 110 yield a nonlinear coordinate witness, yet only 12 remain fully matched after geometric rematching. The first assignment is arbitrary among interval-compatible alternatives. Its poor correspondence shows that a feasibility-only objective can choose geometrically implausible addresses. The geometry-map control uses the target to install links where the independent map permits them. It yields three clean rematches on originally incomplete designs, all on seen topologies. On unseen designs, five of nine arbitrary-panel assignments yield coordinates, two of these pass cuts, and none restores full correspondence. This leaves open the performance of other assignments.

### Does another saved plan help?

We check the [saved candidate beams](../reports/beam_contour_capacity.csv) for the necessary counts and a stronger graph condition. A compatible graph preserves how many stitches join each pair of panels, including self-seams, after renaming sewn panels. Equal degrees are necessary. Each entry counts designs with at least one candidate meeting the given test. Different checks may select different candidates. For the union we pool the original and the [guided](contact-guidance.md) beam. The final row adds seam-count guidance and shifted-image guidance. These are optimistic diagnostics on 76 unseen designs.

| Selection | Enough panels | Enough slots | Same sewn degrees | Compatible graph |
|---|---:|---:|---:|---:|
| Original selection | 33 | 25 | 5 | 3 |
| Original beam | 53 | 38 | 8 | 5 |
| Guided beam | 54 | 38 | 9 | 6 |
| Union | 57 | 39 | 9 | 6 |
| All four beams | 63 | 43 | 9 | 6 |

The original beam offers capacity on 13 additional designs, eleven short of panels and two short of edges in the selected plan. Across all four beams just nine designs have the correct degree multiset and six have compatible contacts. Reordering these candidates cannot supply the missing graph on 70 designs. The next upstream experiment should change how the generator proposes panels and their incident sewn edges, and track excess panels, fidelity and the selected graph along with capacity. Simply adding panels can satisfy this weak necessary condition.

## Replay

Use the [paired development and prefix recovery paths](gather-bands.md#replay) and a fresh pair of home directories C and J. The final queue waits for the existing prefix recovery lock, then checks its manifests. The first eight inputs are reused. The 2,000 reserved inputs remain untouched.

```bash
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
nice -n 19 "$PY" -B scripts/audit_contour_domains.py "$Study/paired" "$REF" "$D" "$G" "$C/paired" --pred "$Validation" --first
nice -n 19 "$PY" -B scripts/replay_contour_domains.py "$Study/paired" "$REF" "$D" "$G" "$C/paired" "$J/paired" --pred "$Validation" --first
bash scripts/run_contour_domains.sh "$PY" "$Study" "$Validation" "$REF" "$D" "$G" "$W" "$C/paired" "$J/paired" "$(git rev-parse HEAD)"
```

The anonymous experiment can run independently using the [role archive](role-amount.md#replay). All per-design assignments, duals and coordinates stay on the research server.

```bash
for mode in --first ""; do
    nice -n 19 "$PY" -B scripts/audit_contour_domains.py "$PAIR" "$REF" "$Z/draw" "$Z/graded" "$C/image" $mode
    nice -n 19 "$PY" -B scripts/replay_contour_domains.py "$PAIR" "$REF" "$Z/draw" "$Z/graded" "$C/image" "$J/image" $mode
done
# Reuse the proposal and structural archives from the contact study.
for mode in --first ""; do
    nice -n 19 "$PY" -B scripts/beam_contour_capacity.py "$PAIR" "$REF" "$Z/draw" "$Z/graded" "$Y/draw" "$Y/plans" "$C/beams" $mode
done
"$PY" -B -m pytest -q -p no:cacheprovider tests/test_{contour_domains,contour_domain_tables}.py
```
