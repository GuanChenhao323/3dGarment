# Executing the protected seam program

Use the generated panel vertices, curves, stitches and primary relations together with a second set of predictions in the same stitch order. The default primary is Emitted, or Continued on a Geometry prefix. Procedure supplies the other predictions using the training address table. All references are indices in the generated drawing. Keep the side of each non-equal instruction even when sorting stitches by their unordered edge pair.

## Inference

From the repository root, use the project environment with the repository, scripts and GarmentCode on PYTHONPATH. The example uses the same private training table as the [development comparison](protect-raw-results.md).

~~~python
from pathlib import Path
from fit_stitch_address_table import load
from experiments.structure.execute_protected import from_program

tables = load(Path(paired_directory), Path(fit_directory), "all")
pattern, trace = from_program(generated_program_text, tables)
~~~

For an independent reader that already returns codes in generated stitch order, call `execute(text, auxiliary_codes)` in the same module. One code per stitch is required. The code `0` requests equality. The code `["gather", 1, 1.25]` selects the second operand as donor with ratio 1.25. The code `["ease", 0, 0.05]` selects the first as donor with an allowance cap. The optional `lookup_primary=True` reverses the readers. The output is a Pattern and a trace of both instruction lists, the endpoint decisions, maximum L1 displacement in mm and number of unsatisfied primary requests. Parsing and solving errors propagate to the caller. Record them as failures in evaluation. Success of this function does not certify cutting or reference agreement.

## Why the endpoint problem is finite

Let $p$ be the generated drawing and $q$ its local projection under the primary commands. The [connected selector](connected-correction.md) produces $z$ by choosing positions from $p$ and $q$. On an unresolved drawing it may keep only the movement needed to preserve the primary requests that pass on $q$. It also checks the auxiliary requests. When a smaller movement would prevent more new violations than it creates, it switches only groups linked by shared changed vertices to an auxiliary request it can rescue. A separate screen handles invalid geometry.

The [final safeguard](protect-raw.md) activates if a primary request still fails on $z$ and an auxiliary request that originally passed now fails. Form the set $H$ of all requests from either reader whose directed residual on $p$ is at most 3 mm. For each changed vertex choose $b_i=1$ to return to $p_i$ or $b_i=0$ to stay at $z_i$. Minimize

$$
\sum_i b_i \lVert p_i-z_i\rVert_2.
$$

A request $h$ depends on the changed endpoints $S_h$ of its two edges. With fixed curve parameters there are at most four distinct endpoints, including when the edges share a vertex. Evaluate the actual curve residual for every local bit assignment. For each assignment $a$ that violates $h\in H$, add

$$
\sum_{i\in S_h:\,a_i=0} b_i + \sum_{i\in S_h:\,a_i=1}(1-b_i)\ \ge 1.
$$

Each inequality excludes exactly that local assignment. Sharing one bit across incident requests forces consistent endpoint choices. A full return to $p$ satisfies every protected request by construction. There are at most $16|H|$ local inequalities, although finding the binary optimum can take exponential time. No new position can exceed the original 10 mm L1 displacement limit. The solver requests zero relative gap and rechecks the nonlinear residuals. A mixed result failing the short-edge, structure or cutting screen reverts to $p$, which need not pass those screens itself.

This argument guarantees feasibility of the protected predicted requests on triggered drawings. It leaves unprotected requests, the correctness of the predictions, missing joins and independent verification open. An input with no warning passes through unchanged. A primary request can be wrong even when its own residual is zero.

## Prior work and scope

[PatternGSL §3](https://arxiv.org/html/2606.24564v1) gives explicit edge references for connections. [SewFusion §3](https://arxiv.org/html/2609.23548v1) separates discrete topology from continuous panel geometry. [EASE Eq. 8](https://arxiv.org/html/2606.29419v1) penalizes differences in corresponding segment lengths while controlling allowance relative to the body. Here the tested variable is the directed relation on a generated pair, which can legitimately request unequal lengths. We compare an emitted operation and a training lookup under a common solver. None of these cited systems is a reproduced baseline in this test.

## Replay check

[Implementation](../experiments/structure/execute_protected.py) · [Interface tests](../tests/test_execute_protected.py) · [Grouped evaluation](protection-groups-results.md)

On the first eight development inputs we executed both primary orders on Program and Geometry with its stored continuation. The 24 accepted calls reproduced both decision traces exactly, and all eight rejections recurred. No prefix case activated the final safeguard. The first triggering output in each of the four conditions also reproduced its connected and protection traces. This is a functional replay, with repeated designs and deliberately selected triggers. It is not a new accuracy estimate.
