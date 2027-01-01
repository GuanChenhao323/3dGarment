# S475. A local repair can displace a correct sewing order

[Protocol](reflection-decoder.md) · [Implementation](../experiments/structure/reflection_decoder.py) · [Recovery](../reports/reflection_decoder_scores.csv) · [Partner changes](../reports/reflection_decoder_changes.csv) · [Paired comparisons](../reports/reflection_decoder_pairs.csv) · [Decisions](../reports/reflection_decoder_gate.csv)

## Intervention before geometry

The [previous experiment](reflected-vertices-results.md) could not add a missing reflected stitch because its operands were already in use. The extended integer decoder chooses one legal plan for each image and can replace occupied partners. For each trained pair and count, let x and y indicate that the two corresponding panel sizes are selected and let z indicate the link. Each side also has a binary opt-out. The equations x = z + u and y = z + v allow a one-sided panel, two independent panels or an active link. The extra cost is log(9) times (u + v) / 2. The active link implies equal sizes in Size, reversed boundary masks in Mask and matching reflected stitch addresses and flips in Joint. The term Joint here labels the **decoder**, distinct from the geometric verification endpoint.

Use identical pooled image scores, endpoint budgets and operation readout in all arms. The 29 rules describe 17 disjoint panel pairs. All 500 outputs passed cover and solver checks in each arm. This is a named planner with a finite local vocabulary. Continuous contours have not yet been drawn.

| Policy | Changed plans | Active links | Declared by name | Graph | Signed order | Exact structure | Numerical sewn | Numerical exact |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Height | 0 | 947 | 859 | 331 | 323 | 195 | 119 | 78 |
| Size | 35 | 988 | 892 | 333 | 322 | 197 | 119 | 80 |
| Mask | 39 | 964 | 889 | 333 | 322 | 197 | 119 | 80 |
| Joint | 42 | 965 | 890 | 334 | 323 | 198 | 119 | 80 |

The Height links are the eligible pairs assigned by S473 for comparison. The other arms choose their links. Name-based declaration hits check the identities of the two panels only. Each numerical score requires the entire set of commands to pass under one correspondence, including donor and amount. Exact keeps free edge positions and sewn omits them.

## Changes and costs

Among the ten missing reflected counterparts with occupied operands, Size restored one, Mask three and Joint two at the original addresses and flip. Every restored counterpart had independent reference support and retained the initiating seam. In Joint the remaining eight stayed occupied and two initiating seams disappeared. This tally refers to the original requested addresses even when the active link changes. The net named stitch gain for Joint was 25 (75 gained, 50 lost). Panel omissions and extras each fell by six. These local measures cannot establish that a garment can be sewn correctly.

Joint differed from Mask on five designs, all with familiar graphs. Their changes in correct named stitches were −2, +6, +1, −1 and 0. Only the +6 case gained an entire correct sewing order. None gained numerical success. Against Height, Joint gained four orders and lost four, a net 0.00 percentage points with a paired 95% interval of −1.11 to +1.11 across 325 contour groups. Retaining free positions recovered two additional numerical programs, both already recovered by Size.

All three alternatives lost two orders on the 42 unfamiliar graphs (6 to 4), with no gains. The losses were already present at Size. One correct order up to relabeling became a 14-panel plan for a 16-panel reference. The named extra count improved by two. In the other design all ten panel sizes were originally correct. Two panels grew from 10 to 12 and 11 to 13 edges, eliminating genuine asymmetry. These effects motivate the [reference information test](reflection-information.md). No policy met the criteria for drawing and projection.

## Reproduction

Use the archive inputs, inputs array and one-thread [setup](band-degree-coverage-results.md#reproduction) and the [run_stage function](repeated-presence-results.md#reproduction). The [earlier mirror study](reflected-vertices-results.md#reproduction) provides the linked training cache, Height plans and correspondence grades. These commands run the eight-case pilot and verification, followed by the inclusive 500 and verification. All records stay in the private study root.

```bash
run_stage experiments.structure.reflection_decoder "${inputs[@]}"
run_stage experiments.structure.grade_reflection_decoder "$ROOT" "$PAIRED" "$REFS"
python -B -m pytest -q -p no:cacheprovider tests/test*reflection_decoder*.py tests/test_reflection_feasibility.py
```

For the five-plan check, compare the selected option vectors in the two corresponding arms of each prediction and subtract their correct named stitch counts in the grade. For the two unfamiliar losses, keep the novel cases where Height passed order and Size failed. Decode the named loop lengths for both plans and compare to reference panel edge counts before computing the differences. These checks are retrospective.

Protocol 7707e2a0, decoder be7e84f4, evaluator f17a995a, aggregate verification 726f0fa7.

```text
reflection_decoder        1fa5e31d999555bbd58f0b0bb71005bef5abe34ae4eeca8cd28dc22fceca288b
reflection_decoder_grade  ddcc65a18d77ff9518f5dcb3b48fd92193b6db7878585efb4af15e94ee231d0e
```
