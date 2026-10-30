# GarmentDiffusion — writing-structure analysis

Status: FULL (arXiv HTML v4 read in full; Tables 1–3 recovered from the IJCAI PDF).

## 0. Metadata
- Title: GarmentDiffusion: 3D Garment Sewing Pattern Generation with Multimodal Diffusion Transformers
- Authors: Xinyu Li (first) … Yuanda Wang (last); Qi Yao is project lead. Zhejiang Univ. + Shenfu Research.
- Venue: IJCAI 2025. arXiv 2504.21476 (v4, Sep 2025). https://arxiv.org/abs/2504.21476
- One line: a DiT that denoises all edge tokens of a 3D-placed sewing pattern in parallel, conditioned on text / sketch / incomplete pattern via decoupled cross-attention; 10× shorter sequences and ~100× faster than SewingGPT.

## 1. Abstract — sentence by sentence
- S1 [context: why patterns matter] "Garment sewing patterns are fundamental design elements that bridge the gap between design concepts and practical manufacturing."
- S2 [importance of the task] "The generative modeling of sewing patterns is crucial for creating diversified garments."
- S3 [limitation of prior work, two-pronged] "However, existing approaches are limited either by reliance on a single input modality or by suboptimal generation efficiency."
- S4 [we present X + what it outputs + inputs] "In this work, we present GarmentDiffusion, a new generative model capable of producing centimeter-precise, vectorized 3D sewing patterns from multimodal inputs (text, image, and incomplete sewing pattern)."
- S5 [key idea 1: representation, with a number] "Our method efficiently encodes 3D sewing pattern parameters into compact edge token representations, achieving a sequence length that is 10× shorter than that of the autoregressive SewingGPT in DressCode."
- S6 [key idea 2: mechanism] "By employing a diffusion transformer, we simultaneously denoise all edge tokens along the temporal axis, while maintaining a constant number of denoising steps regardless of dataset-specific edge and panel statistics."
- S7 [headline efficiency result] "With all combination of designs of our model, the sewing pattern generation speed is accelerated by 100× compared to SewingGPT."
- S8 [SOTA claim + datasets] "We achieve new state-of-the-art results on DressCodeData, as well as on the largest sewing pattern dataset, namely GarmentCodeData."
- S9 [project page]

Logic chain: patterns bridge design→manufacturing → generative modeling matters → prior work: single modality OR slow → GarmentDiffusion (multimodal, precise, vectorized) → idea 1 compact edge tokens (10×) → idea 2 parallel denoising, constant steps → 100× speed → SOTA on two datasets.

## 2. Introduction — paragraph by paragraph
- P1. First sentence: "Digital garment modeling has emerged as a pivotal research area for fashion design, with garment sewing patterns being essential in transforming design concepts into tangible garments." Content: one more sentence listing prior work along two axes (scaling datasets vs. new parametric/learning methods). Function: background + importance. Transition to P2: implicit — P2 opens by walking the dataset axis chronologically ("The first attempt …").
- P2. First sentence: "The first attempt Korosteleva and Lee (2021) was made to build a synthetic garment sewing pattern dataset using a parametric approach, with ~20K sewing patterns." Content: data history — 20K dataset too small/simple; GarmentCodeData 5× larger (~115K) via garment programs; but datasets are unimodal, so paired conditional training is hard; SewFactory gives 1M image–pattern pairs but inherits limited geometry. Function: prior approach A (data) and its limits, told as a chain of "However … Subsequently … However … has recognized this problem … still limited". Transition to P3: "Another challenge lies in …".
- P3. First sentence: "Another challenge lies in efficiently modeling the generation of sewing patterns to make it more applicable to real-time scenarios." Content: SewFormer = discriminative/deterministic → low diversity; DressCode/SewingGPT = autoregressive VQ → works on simple data but token length 2K→18K on GarmentCodeData, infeasible; plus coarse GPT-4V captions. Function: prior approach B (models) and its limits, each method gets "introduces X … which restricts/faces Y". Transition to P4: "In this paper, we rethink the modeling paradigm …".
- P4. First sentence: "In this paper, we rethink the modeling paradigm of sewing patterns, questioning whether the vector-quantized encoding scheme and autoregressive next-parameter prediction in DressCode are efficient for sewing pattern generation." Content: inspiration (BRepGen); edge parameters go into the embedding dimension, all edges denoised in parallel; concrete token arithmetic (18,135+2 vs 1,443); redesigned annotation pipeline (brief + detailed text); sketches as image interface; pattern completion as a by-product. Function: key insight + our method + what it enables. Transition: "To sum up, our contributions to the community are as follows:".
- P5. Contributions list (verbatim):
  1. "We present a new generative model, GarmentDiffusion, pushing the limits of diffusion-based modeling paradigm for multimodal sewing pattern generation."
  2. "We propose an efficient edge encoding scheme that significantly reduces the token sequence length of sewing patterns, achieving a substantial speedup compared with the autoregressive approach, i.e., DressCode."
  3. "We validate the effectiveness of our model on SewFactory, DressCodeData, as well as the largest and most challenging GarmentCodeData, and establish a strong baseline with comprehensive and quantitative evaluation metrics."
  4. "We provide new multimodal data annotation pipelines that can generate both brief and detailed text descriptions, as well as garment sketches for sewing patterns, enabling multimodal sewing pattern generation."

Intro logic chain: patterns matter → data axis: small→large but unimodal → model axis: deterministic (no diversity) vs autoregressive (too long, coarse captions) → rethink: edge-token + parallel diffusion (with explicit token count) → plus annotation pipeline + sketch interface + completion → 4 contributions (model, encoding, benchmark, data).

Writing lesson: the two "challenge" paragraphs are each organised as a mini-history where every named method gets one sentence of credit and one sentence of limitation; the method paragraph quantifies the insight (token counts) before describing it.

## 3. Related work
Subsections: 2.1 Garment Sewing Pattern Generation; 2.2 Conditional Diffusion Models.
- 2.1 opens: "Existing research on garment generation can mainly be divided into 3D-based and sewing pattern-based approaches." Grouping: 3D-based (by technique: 3DGS, UDF, volumetric rendering, latent) → one-sentence dismissal: "However, these garment models often have topological imperfections that make them unsuitable for manufacturing." Then pattern-based, chronological: flattening/optimisation → datasets enable data-driven → SPnet, NSM, NeuralTailor, SewFormer, Panelformer, DressCode → concurrent (Design2GarmentCode, ChatGarment, AIpparel, SewingLDM), one clause each. Closing/positioning: "SewingLDM … applies a latent diffusion model with two-stage training to generate patterns, incorporating various handcrafted losses. Our model adopts a single-stage training with MSE loss, achieving improvements in modality diversity, performance, and efficiency."
- 2.2 opens: "A large portion of current research on diffusion models originates from Ho et al.; Rombach et al., with a forward chain that perturbs data into noise and a reverse chain that converts noise back into data." Grouping: generic diffusion/DiT/IP-Adapter, then diffusion for CAD (BRepGen, VQ-CAD). Closing: "The success of diffusion models in synthesizing structured CAD models suggests that similarly structured sewing patterns could also be generated through a reverse diffusion process." (analogy-based justification rather than "unlike").

## 4. Method
- No separate overview paragraph; Section 3 starts directly with 3.1 and three figures (token representation, framework, annotation pipeline). The framework overview is in 3.2's first paragraph: "Our model follows the design of DiT architecture. It accepts multimodal inputs to control the generation of sewing patterns." It references Figure 3; order previewed = training (tokens → shuffle → noise → predict noise) then generation.
- Subsections: 3.1 Sewing Pattern Representation (Edge representation; Pattern representation); 3.2 Pattern Generation with GarmentDiffusion (Pattern preprocessing; Token embeddings; Conditional training).
- Definition introduced: "A 3D pattern consists of variable number of panels, with each panel being a closed shape made up of multiple edges. Since the edges are connected end-to-end, we only need a start point e_j ∈ R^3 and control points c_j ∈ R^3 of Bézier curves to represent the geometry of the j-th edge." — i.e. state the object, then argue the minimal parameterisation, then list extras (arc params a_j, stitch tag s_j = averaged 3D midpoint of matched edge pair, flag f_j), then write the concatenation E_j = e⊕c⊕a⊕s⊕f.
- Formula motivated-then-stated: "To distinguish the edge tokens among different panels, we construct a panel-level look-up embedding table Emb_P ∈ R^{M×C} … Finally, we compute the edge token embedding as:" x_j = φ(Ẽ_j) + Emb_P(i) + Emb_E(j) + T(t) (Eq. 1).
- Design choice justified: "To achieve both text-to-pattern and image-to-pattern generation with fine-grained control, we inject the conditions using cross-attention layers rather than adaLN-Zero layers." Then "we follow the practice [IP-Adapter] to employ decoupled cross-attention layers that use separate key and value projection matrices" (Eq. 2); justified again empirically in the ablation (Table 5). Also: panel shuffling is justified by "To support the pattern completion".

## 5. Evaluation design
- Datasets: SewFactory (13,707 patterns, ≤14 panels, ≤12 edges), DressCodeData (19,683; ≤10/≤10), GarmentCodeData v2 (115,195; ≤37 panels, ≤39 edges). A filtered GCD subset (≤10 panels, ≤12 edges) is made only because SewingGPT cannot train on full GCD.
- Metrics (Sec. 4.3, adopted from SewFormer and NeuralTailor): Panel L2 (2D panel coordinate L2, centroids at origin, cm), #Panel and #Edge ("the accuracy of correctly predicted patterns within all patterns, based on the number of panels in each pattern and the number of edges in each panel"), Rot L2, Trans L2, and Precision/Recall/F1 on paired stitches "with respect to all edge relations". No simulation success rate, no validity metric, no user study, no Chamfer on draped garments.
- Baselines: SewingGPT (DressCode) on DressCodeData and GCD subset; SewFormer (retrained) on SewFactory. No comparison to ChatGarment/AIpparel/SewingLDM numerically.
- Ablations: input modality (Table 4; brief/detailed/sketch combos, text-only, image-only); condition injection (cross-attention vs adaLN-Zero, Table 5); denoising steps (Fig. 5: more steps do not help; 50 chosen).
- Limitations paragraph (4.7) admits: "they still lack stitching information on edge and panel connectivity, which can compromise garment simulation."

## 6. Numbers and claims worth citing
- Token count: 18,135+2 tokens/steps for SewingGPT vs 1,443 tokens for ours at 9 params/edge, 39 edges/panel, 37 panels (Intro P4).
- "within a second using a single A10 GPU" (Fig. 1 caption); 100× faster than SewingGPT (abstract).
- Table 1 (DressCodeData, detailed captions): Ours Panel L2 6.53 cm, #Panel 0.989, #Edge 0.999, F1 0.989 vs SewingGPT 8.35 / 0.979 / 0.946 / 0.973. With DressCode's original GPT-4V captions SewingGPT drops to F1 0.825.
- Table 2 (GCD subset, detailed): Ours Panel L2 11.9, #Panel 0.815, #Edge 0.786, F1 0.553 vs SewingGPT 13.4 / 0.762 / 0.733 / 0.589 — the paper admits "it lags in stitching edge prediction, likely due to the lack of stitching information in the prompt."
- Table 3 (SewFactory): Ours ≈ SewFormer on Panel L2 (3.73 vs 3.76), F1 0.942 vs 0.946; better #Panel 0.883 vs 0.859.
- Table 4 (full GCD, multimodal train): best = detailed text + sketch: Panel L2 6.68 cm, #Panel 0.670, #Edge 0.819, F1 0.560; text-only brief gives #Panel 0.287, F1 0.244 — i.e. on full GCD, stitch F1 is only ~0.56 even in the best setting.
- 12 DiT blocks, dim 768, 8 heads; 50 denoising steps; trained on 8×A10.

## 7. Relevance to OUR idea
- Enforcement of seam-length equality / symmetry / darts / ease at generation time: none. Stitches are regressed as a 3D "stitch tag" midpoint per edge plus a binary flag; matching is implicit by proximity of tags. Edge lengths are free continuous outputs; nothing forces matched edges to agree in length. No dart or symmetry concept; panel order is even shuffled during training.
- Validity/sewability/editing/manufacturing/CAD export: motivates by manufacturing (S1, conclusion: "bridges the gap between creative garment design and manufacturing") but never measures sewability or simulation success; editing is only "pattern completion" (fix some panels, generate the rest). Output is a vectorised 3D-placed pattern, not a CAD file.
- Supports our gap statement: "they still lack stitching information on edge and panel connectivity, which can compromise garment simulation." (4.7) and the low stitch F1 (0.55–0.56) on GarmentCodeData (Tables 2, 4). Also 2.1: 3D methods "often have topological imperfections that make them unsuitable for manufacturing" — the same critique applies to free-form pattern regression.
- Threat to novelty: low. The closest overlap is the claim of "centimeter-precise, vectorized 3D sewing patterns"; precision here is per-coordinate L2, not constraint satisfaction. Pattern completion is a weak form of editing we should explicitly contrast with re-solving under constraints.

## 8. Reusable sentence skeletons
1. "[Objects] are fundamental design elements that bridge the gap between [upstream stage] and [downstream stage]."
2. "However, existing approaches are limited either by [limitation A] or by [limitation B]."
3. "In this work, we present X, a new [kind of model] capable of producing [adjective, quantified]-precise [output] from [inputs]."
4. "Another challenge lies in [property], to make it more applicable to [setting]."
5. "In this paper, we rethink the [paradigm] of [task], questioning whether [assumption in prior work] is [efficient / necessary] for [task]."
6. "Specifically, with parameters set to [concrete numbers], [baseline] requires [N] tokens and steps …; in contrast, our model only needs [M]."
7. "The success of [method family] in synthesizing structured [domain A] suggests that similarly structured [domain B] could also be generated through [mechanism]."
8. "While this method is effective in generating simple [objects], it faces significant challenges when applied to [harder dataset]. For example, [quantified failure]."
