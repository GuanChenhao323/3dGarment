# AutoSew (Ríos-Navarro et al. 2026) — writing-structure analysis

Status: FULL (abstract, intro, related work, method, dataset, metrics, ablations, limitations, read through the fetch tool
on arXiv HTML v1). Short fragments in quotation marks are verbatim; everything else is close paraphrase [para]. Internal
study only.

## 0. Metadata
- Title: AutoSew: A Geometric Approach to Stitching Prediction with Graph Neural Networks
- Authors: Pablo Ríos-Navarro (first, Universidad Rey Juan Carlos), Elena Garces (Adobe Research, France), Jorge
  Lopez-Moreno (last, Universidad Rey Juan Carlos)
- Venue: arXiv:2602.22052 [cs.CV], 25 Feb 2026. WACV 2026 per the supervisor. arXiv v1 does not state a venue.
- One-liner: stitch correspondences from 2D panel contours alone. The model has no panel names, no notches and no 3D. A
  GNN embeds every stitching edge, and a differentiable optimal-transport (Sinkhorn) matcher pairs edges, with a
  dustbin for unstitched edges and a threshold rule for 2-to-1 seams. It also releases M-E.GarmentCodeData.
- Line: stitch inference from panels, with Berthouzoz 2013, Wang 2026 (`seamcorrespondence.md`) and Rodríguez 2026.

## 1. Abstract — sentence by sentence
- S1 [context + difficulty] garment assembly automation is hard because annotation standards and semantic cues are
  missing [para].
- S2 [prior camp, one limit] prior methods rely on panel labels or handcrafted heuristics, so they fail on
  "non-conforming patterns" [para].
- S3 [we present X] AutoSew predicts stitch correspondences from geometry only, using 2D contours [para].
- S4 [mechanism] graph matching with a GNN and a differentiable optimal transport solver, including multi-edge links
  [para].
- S5 [asset] GarmentCodeData is updated with multi-edge annotations for over 18k patterns [para].
- S6 [evidence] 96 % F1, and 73.3 % of test garments are assembled without error [para].
- S7 [claim] geometry alone can guide stitching [para].
- S8 [release] the dataset and code are online.

Logic chain: missing labels → prior methods need labels → geometry-only matcher → multi-edge data → F1 and the share of
garments fully correct → geometry suffices. The gap is "labels are missing", not "the result is not sewable".

## 2. Introduction — paragraph by paragraph
- P1 — opens "The fashion industry faces a dual challenge." Content: legacy 2D patterns must be digitized for 3D
  assembly. Function: motivation (the industrial backlog).
- P2 — opens "In contrast with previous approaches, we propose AutoSew." Content: GNN edge embeddings without semantic
  or 3D input. Function: our method.
- P3 — content: most datasets and methods assume one-to-one stitching, which motivates the multi-edge dataset. Function:
  second gap, the hard case.
- Contributions list: dataset / geometry-only method / GNN plus differentiable OT for variable sizes / ablations.

## 3. Related work
- Downstream uses: simulation initialization (Liu et al.) needs full stitch information. AutoSew is cast as its
  supplier.
- Early automatic stitching: Berthouzoz et al. use semantic labels and notches. 68 % GSP and 87 % F1 on 50 garments,
  with no public code or data.
- Datasets: GarmentCodeData (scaled to 115k), criticized as synthetic and one-to-one only.
- Reconstruction methods: NeuralTailor 65.5 % F1, Panelformer 79.2 % F1, SewFormer 2.8 % on the updated release (per
  Nakayama et al.). The protocol is called biased.
- Concurrent: GarmageNet / GarmageJigsaw, which use 2D plus 3D.
- Graph matching: SuperGlue and partial matching with dustbins. AutoSew builds on OT matching with a dustbin.
- Positioning: purely geometric, with no names, no notches and no 3D.

## 4. Method
- Input: one node per stitching edge, with a 24-d feature vector. The 22 raw features are 18 local shape descriptors
  (vertices, length, orientation, curvature type and parameters) and 4 topological ones (left and right interior angle,
  panel edge count, panel id). Geometry is scaled by 1/100, angles are encoded as sin and cos, edges are sorted
  anticlockwise and panels are translated to the origin.
- Graph: the nodes are all stitching edges of the garment. Links follow the pattern topology.
- GNN: GraphSAGE, mean aggregation, 5 layers, 512 hidden units, 128-d output embedding.
- Matching: the cost is the inner product of embeddings, and the edge set is matched to itself with self-pairs excluded.
  A learnable dustbin score takes unstitched edges. Sinkhorn runs 100 iterations. The loss is the NLL of the GT matches
  and dustbin assignments.
- Decoding: symmetrize P as (P + Pᵀ)/2, keep the row maximum, plus any entry with p ≥ τ_multi = 0.4. This threshold
  rule produces 2-to-1 seams. N-to-1 beyond two is future work.
- Output: a hard edge-to-edge assignment. There is no relation type, no factor and no length check.

## 5. Evaluation design
- Dataset: M-E.GarmentCodeData, 18,003 patterns derived from GarmentCodeData v2 (about 128k, one-to-one only).
  - Sleeves: mirror the back sleeve and cuff, merge the halves when length and curvature match, collapse adjacent edges
    and transfer the stitch labels. The result is one sleeve panel stitched to the front and back torso (2-to-1).
  - Torsos: front and back torso are unified into one panel, keeping the original stitch map.
  - Split: random 80/10/10, without per-split counts.
- Metrics: TP / TR / TF1 over stitch correspondences on the hard matrix, dustbin excluded. MEP / MER / MEF1 are the same
  measures on multi-edge links only. GSP is the share of test patterns with every GT correspondence correct.
- No simulation metric. The draped avatars in the figures are qualitative.
- Baselines: no same-benchmark table. The comparison uses other papers' numbers on other data.

## 6. Numbers and claims worth citing
- M-E.GCD test: TP 96.1, TR 96.3, TF1 96.2; MEP 80.4, MER 89.5, MEF1 84.7; GSP 73.3.
- GCD v2 (one-to-one): P 97.19, R 96.93, F1 97.06, GSP 80.60.
- Ablations, TF1 / MEF1 / GSP:

  | Variant | TF1 | MEF1 | GSP |
  |---|---|---|---|
  | Full | 96.2 | 84.7 | 73.3 |
  | w/o panel id | 87.7 | 72.4 | 45.3 |
  | w/o topology features | 78.8 | 73.7 | 30.5 |
  | MLP instead of GNN | 93.7 | 80.6 | 58.6 |
  | 3 layers | 94.3 | 81.8 | 61.8 |
  | 7 layers | 96.0 | 78.9 | 71.6 |

- Sinkhorn: 100 iterations take 7 ms, against 26 ms for 500, at the same F1.
- Limitations as stated:
  - mainly 2-to-1;
  - τ_multi is fixed and may need retuning;
  - identical panel shapes give valid alternatives that are scored as errors;
  - evaluated only on the authors' modified dataset, with no real-world validation.

## 7. Relevance to OUR idea
- Enforcement: none at generation time. This is post-hoc inference on given panels. Edge length is only an input
  feature. Length and curvature compatibility are used only when building the merged dataset, and no length equality
  is enforced at inference. There is no ease or gather, and no sewability check.
- Supports our gap statement.
  - (a) The best geometry-only matcher still gets only 73.3 % of garments fully correct (GSP). Garment-level correctness
    is the hard target, not edge F1. This is the same lesson as our schema-rejection numbers.
  - (b) A correspondence alone does not say how the edges are joined. AutoSew outputs which edges meet, while our
    relation says what is declared about them (seam_equal, ease or gather with a factor). Iron rule 1 is outside their
    problem.
  - (c) Their identical-shape failure is a geometry-only ambiguity. It is the inference version of why we never infer
    intent from geometry.
- 2-to-1 seams: their merged sleeve is the multi-edge case (one sleeve edge to the front and back armhole). Our harvest
  never has a true 2-to-1 edge. GarmentCode's `StitchingRule.match_interfaces` subdivides the longer side at the
  projected-length fractions of the other side, so the stored pattern has one stitch per edge pair, with a split
  vertex on the single-edge side. Each stitch carries its own relation (iron rule 2 per stitch). In the 20k build no
  edge is in two stitches. A model that reads AutoSew-style merged panels would first need the split vertex inserted.
- Threat to novelty: none direct. It is complementary, since they recover correspondences and we generate declared
  relations.
  - M-E.GCD is a candidate stitch-recovery benchmark.
  - Using it would need our relation labels on its merged panels, which do not exist. Not planned.
- Cite as the strongest geometry-only stitch matcher and as the 2-to-1 data source.

## 8. Reusable sentence skeletons
1. "[Task] remains hard to automate because [annotation standards / semantic cues] are missing; prior methods rely on
   [labels / heuristics] and therefore fail on [non-conforming inputs]."
2. "We cast [task] as [graph matching] over [elements], embedding each with a [GNN] and pairing them with a
   differentiable [optimal transport] solver, with a dustbin for [unmatched elements]."
3. "Edge-level F1 is high, but only [GSP] % of [garments] are fully correct; garment-level correctness is the metric
   that decides usability."
4. "[N-to-1 beyond two / adaptive thresholds] are left to future work."
