# Training a neutral draft for shared endpoint motion

The [new graph hits](vote-reach-results.md) include drawings excluded by individual seam tests and two more excluded only after coupling the vertices. The [earlier vertex loss](vertex-reachability.md) gives both endpoints of every edge their full independent allowance. We test a lower bound that accounts for the fact that one panel vertex can only move once. It supervises the initial Free drawing. Runtime input, topology and projection stay fixed.

## A lower bound for this closure model

On the integrated neutral drawing, let d be an oriented sewn chord, L the model's estimated sewn length, and u the endpoint motions. A solver change that scales d by a positive factor and preserves normalized curve shape changes its length by

    L / ||d||₁ · sign(d) · (u_end − u_start).

This equality holds for parallel changes. Extending that expression to arbitrary u and dropping curve support and endpoint consistency with unsewn edges is a relaxation. In diagonal vertex coordinates (x+y,x−y) the per-vertex L1 limit is a box of half width 10 mm. Write both signed inequalities for each declared operation as b + A u ≤ 0. Include 3 mm tolerance on each side. Use donor first. For gather ratio r the two rows use coefficients (1/r,−1) and (−1/r,1), for ease fraction e they use (1/(1+e),−1) and (−1,1), and for equality r=1. Skip a pair for this auxiliary loss if either chord is shorter than 1e-6 mm in L1. Lengths use the existing differentiable training quadrature. This proxy cannot certify a serialized curve until exact remeasurement.

Penalize positive residuals by a Huber loss of width 12 mm. For any vector w with entries in [0,12], the sum of penalties in squared mm after an admissible motion is bounded below by

    wᵀ b − ||w||²/2 − 10 ||Aᵀ w||₁.

This follows by keeping one feasible linear term in the Huber variational formula and minimizing that linear function over the box. Independent gives each incidence its own motion. Its exact relaxed optimum clips b minus 10 times the absolute coefficient sum per row to [0,12] for the weights. Shared starts at these weights and accounts for cancellation at each common vertex. For additional candidates, start primal motion at zero. For 16 iterations, clip b + A u to [0,12] to obtain w. Take a projected gradient step in u using the diagonal majorizer |A|ᵀ |A| 1, skipping zero entries. Keep the largest dual value per garment, including the independent weights. The shared bound dominates the independent bound even with finite iterations. Neither estimator needs to attain the dual optimum. Stop gradients through the weights and the motion coefficients, keeping the length gradient through b. Normalize by 12 × 120 and by seam count to match a smooth L1 in 120 mm units with beta 0.1.

## Controlled study

Use the original Free architecture, data, seed, optimizer, epoch orders and four loss terms. Compare adding 0.25 times Independent or Shared. Both use the same program labels during training only. Neither sees reference operations, validation geometry or assignment choices at inference. Test cancellation, disjoint edges, repeated endpoints, ease, donor orientation, degenerate chords and the lower bound under sampled motions. Run two epochs on 128 inputs with exact Free weight replay. Require finite gradients, no violations of bound ordering, a positive extra bound on at least one real training design, and a change to a training gradient or parameter before scaling to 18 epochs over 10,000 training examples. Retain both histories including coverage and skipped pairs.

Use the image-only Joint action streams, frozen curve and Separate heads and original early construction and 10 mm projection, with Interval as the attached declaration. Seal eight and then all 500 predictions before independent grading. Recompute initial and final assignments. Primary comparison is signed verification for Shared versus Independent. Report complete matches, signed Joint, cutting failures, T2, IoU and stitch F1, including all failures and the usual 111 and 42 design subsets. Use 10,000 paired design resamples with seed 1212. Before considering replacement require a strict gain in signed verification and signed Joint over both Independent and Free, no increase in cutting failures and neither fidelity mean lower by more than .001 versus either. These are development decisions.
