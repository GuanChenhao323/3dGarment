# PatternGSL — writing-structure analysis

Status: FULL (arXiv HTML v1 read in full via HF Papers mirror; supplementary not read).

## 0. Metadata
- Title: PatternGSL: A Structured Specification Language for Template-Free and Simulation-Ready 3D Garments
- Authors: (first author name garbled in the mirror; project page lagrangeli.github.io/PatternGSL) … Yifan Peng (last). HKUST(GZ), CMU, LIGHTSPEED, HKU.
- Venue: ACM SIGGRAPH 2026 / TOG (submission id 185). arXiv 2606.24564 (Jun 2026). https://arxiv.org/abs/2606.24564
- One line: a canonicalised JSON "garment specification language" (panels, parameterised edges, explicit stitch pairs) predicted by a fine-tuned Qwen3-VL from a single image, decoded deterministically with rule-based repair, and simulated; 300K image–GSL dataset; 99.2% draping success.

## 1. Abstract — sentence by sentence
- S1 [problem statement] "Reconstructing realistic, physically plausible garments from a single image remains a fundamental challenge."
- S2 [two prior camps, each with a limit] "Template-free methods capture surface geometry but lack explicit sewing structure for simulation; while programmatic systems are simulation-ready but constrained by predefined templates."
- S3 [the root cause, named] "This reveals a fundamental representation gap between geometric reconstruction and structured garment construction."
- S4 [we present X = representation] "We present PatternGSL, a structured garment representation in the form of a template-free and learnable specification language that encodes complete sewing patterns, including panel boundaries, parameterized seams, and explicit stitch topology, in a compact and standardized form."
- S5 [what the representation buys] "PatternGSL preserves the physical rigor of pattern-based models while removing template dependence, elevating sewing structure as a first-class target for generative modeling."
- S6 [the model + decoder; pre-empting a criticism] "We further propose a vision-language framework that predicts PatternGSL specifications directly from a single image and decodes them into garments using lightweight deterministic validity handling, without optimization-based refinement or manual cleanup."
- S7 [dataset contribution] "In addition, we introduce PatternGSLData, the first large-scale image-to-GSL paired dataset comprising 300K samples …"
- S8 [evidence, listed by evaluation axis] "Experiments demonstrate improved pattern accuracy over prior baselines, explicit sewing-structure recovery, reliable cloth simulation, and pattern-level editing through the same deterministic decoding pipeline."
- S9 [release]

Logic chain: hard problem → camp A (geometry, no structure) vs camp B (structure, template-bound) → named root cause "representation gap" → new representation (language) → properties it preserves/removes → VLM predicts it + deterministic decode (no optimisation / cleanup) → dataset → evidence along four axes.

## 2. Introduction — paragraph by paragraph
- P1. First sentence: "Reconstructing realistic and physically plausible garments from images remains a key challenge in digital fashion and 3D reconstruction." Content: practical solutions must support simulation; implicit/neural methods are visually plausible but "geometry-first formulations obscure sewing structures and tend to smooth out sharp seams". Function: background + prior approach A and its limit. Transition: "At the other end of the spectrum, …".
- P2. First sentence: "At the other end of the spectrum, recent programmatic systems for garment modeling highlight the advantages of explicit structure." Content: GarmentCode praised (modular, simulation-ready, precise control), then "Nonetheless, GarmentCode's expressiveness is rooted in hand-crafted garment programs and predefined components, which constrain the space of admissible topologies." Function: prior approach B and its limit. Transition: "These observations reveal a persistent representation gap."
- P3. First sentence: "These observations reveal a persistent representation gap." Content: what real garments are (panels + seam curves + stitching), then a requirements list for the ideal representation: physical rigor + template-free flexibility + learnability; must explicitly encode panels/curves/stitches; must be regular/standardised to be a stable target. Function: root cause → desiderata. Transition: "To this end, we introduce …".
- P4. First sentence: "To this end, we introduce PatternGSL, a new representation that rethinks how sewing patterns are encoded for learning and simulation." Content: "Rather than treating garments as fixed, hand-crafted programs … PatternGSL reframes sewing patterns as a regularized, extensible, and learnable specification." First-class primitives = panels, seam curves, stitch correspondences. Function: key insight / our representation. Transition: "Representation-wise, … Algorithm-wise, …" (explicit two-part labelling).
- P5. First sentence: "Representation-wise, as shown in Fig. 2, we organize garments into a clear hierarchy of panels, parameterized edges, and stitches, explicitly separating continuous geometry from discrete topology while preserving their correspondence." Content: curves regularise shape; stitches are explicit pairs "rather than being inferred heuristically"; then "Algorithm-wise, we formulate single-image garment reconstruction as the problem of generating a PatternGSL configuration" — VLM predicts, parser + deterministic validity handling, straight to simulator. Function: our method (representation then algorithm). Transition: "Beyond reconstruction, …".
- P6. First sentence: "Beyond reconstruction, PatternGSL's explicit parameterization enables direct and intuitive pattern editing." Content: resize panels, reshape curves, remove parts; same decoder; results headline "achieving 99.2% simulation success while supporting flexible pattern editing." Function: what it enables + results. Transition: "In summary, our contributions are:".
- Contributions (verbatim bullets):
  - "A structured and template-free garment specification language, dubbed PatternGSL, that regularizes sewing patterns as a learnable representation, explicitly encoding panels, edges, and stitches while supporting arbitrary garment topologies;"
  - "A vision-language-based generation framework that predicts PatternGSL directly from a single image, together with a parser and deterministic decoder that converts the prediction into complete sewing patterns for simulation;"
  - "PatternGSLData, the first large-scale image-to-GSL paired dataset comprising 300K samples (250K synthetic + 50K photorealistic) with complete panel, edge, and stitch annotations, enabling supervised VLM training;"
  - "Empirical validation on pattern accuracy, stitch correctness, draping reliability, editing validity, and in-the-wild generalization."

Intro logic chain: implicit methods (no structure) → programmatic (structure, template-bound) → "representation gap" + desiderata → new language → representation-wise / algorithm-wise → editing + 99.2% → 4 contributions (language, framework, data, validation).

## 3. Related work
Subsections (paragraph headings, not numbered): 3D Garment Reconstruction; Sewing Pattern Representations; Generative Models and Structured Prediction.
- "3D Garment Reconstruction." opens: "Template-based approaches deform predefined meshes using parametric body models." Groups: template-based → implicit → layer separation/benchmarks → text-driven. Closes: "These output meshes or implicit fields rather than simulation-ready sewing patterns."
- "Sewing Pattern Representations." opens: "Existing approaches show the value of explicit sewing structure but often tie prediction to predefined garment families." Groups: NeuralTailor / SewFormer / GarmentCode, then a second paragraph on output-space differences (GarmentX autoregressive, Dress-1-to-3 3D recovery, GarmentImage raster, GarmentDiffusion). Positioning sentences: "Our work builds on this sewing-based view, but targets a canonicalized sequence representation for learning … Thus PatternGSL is not only a JSON serialization of sewing patterns, but a stable output space for image-conditioned generation."
- "Generative Models and Structured Prediction." opens: "Diffusion models achieve remarkable success in image synthesis with classifier-free guidance." Groups: diffusion, 3D generation, structured outputs (layouts, motion), VLMs + LoRA. Closes: "We leverage VLMs by designing GSL as a compact structured format."

## 4. Method
- Section 3 "PatternGSL" opens with Fig. 2 and 3.1 Design Goal: "The goal of PatternGSL is to make sewing structure a direct prediction target. A garment pattern is naturally discrete-continuous: panels define 2D fabric pieces, boundary curves define their shape, 3D transforms initialize draping, and stitches define how edges are assembled." References Fig. 2 (four-quadrant figure). Previews: compact / expressive / explicit, geometry vs topology separation via indexed references.
- Subsections: 3.1 Design Goal; 3.2 Representation Design (Panel Geometry; Edge and Curve Representation; Stitch Topology); 3.3 Canonicalized Encoding; 3.4 Deterministic Decoding and Validity Handling; 3.5 Representation Properties. Then Section 4 Image-to-Pattern Prediction via VLM: 4.1 Problem Formulation; 4.2 Model Architecture; 4.3 Dataset Construction; 4.4 Training Strategy.
- Definition introduced: "We instantiate PatternGSL as a hierarchical JSON structure with three components (Fig. 2, top-left): (1) a meta block storing the scale factor σ_scale, panel count, and boundary sample count N_s; (2) a panels array storing geometry and placement; and (3) a stitches array storing topology."
- Formula motivated-then-stated: "To make numeric tokens stable across garment sizes, local coordinates are normalized as (1) v_gsl = σ_scale · v_local." Likewise Eq. 3 is preceded by "The task is conditional sequence generation:".
- Design choices justified: "To avoid absolute control-point coordinates that vary with garment scale, curve parameters are expressed relative to each edge endpoint." and "Critically, straight edges omit sample points entirely, reducing token count substantially since most garment edges are straight". Stitches: "This explicit encoding avoids ambiguity when geometrically close edges (e.g., front and back necklines) belong to different panels."
- 3.5 lists four named properties (Canonical topology, Geometric precision, Token efficiency, Editability), each with one quantified sentence (e.g. quantisation error ε < 0.04 mm "below typical simulation tolerances (~0.1 mm)"; "Typical garments encode within ~10K tokens").

## 5. Evaluation design
- Section 5 opens with an enumerated plan: "(1) quantitative comparison …; (2) ablation studies …; (3) pattern editing …; (4) qualitative comparison; and (5) in-the-wild generalization."
- Dataset: PatternGSLData (257,956 garments, 2.84M panels, 8.17M stitches; 6.91 edges/panel, 31.66 stitches/garment avg); validation set includes unseen topologies.
- Baselines: SewFormer, LGM, GarmentX, GarmentImage (Dress-1-to-3 excluded with a stated reason).
- Metrics (exact): 2D Chamfer (mm), 2D IoU (%), Stitch Acc (%); Success Rate (%) ("draping success rate"), 3D Chamfer (mm) after simulation. Fixed simulation protocol for all: "sim_fps=60, sim_substeps=10, and max_sim_steps=2400" (NVIDIA Warp).
- Validity definition (verbatim, as close as the paper gets): "We further measure generation reliability before and after deterministic validation. The raw JSON validity rate is 100.0%, the strict no-repair simulator-ready rate is 95.31%, and the final simulator-ready rate after deterministic validation is 99.2%." and "Strict no-repair failures are dominated by seam and topology inconsistencies and degenerate triangles rather than syntax errors". There is no formal predicate for "success"; it is "passes the fixed simulation protocol".
- Ablations: boundary sample count N_s ∈ {4,8,16} and scope (curved-only vs all edges); VLM size/finetune (4B LoRA, 4B frozen encoder, 4B full, 8B full).
- Editing eval: 40 edited patterns, 100% draping success. Robustness: missing/inconsistent back view.
- In-the-wild: 7 samples in the main paper (100% success; GarmentX fails 3/7, SewFormer 6/7), 524 in supplementary. No human user study.

## 6. Numbers and claims worth citing
- Table 1: 2D Chamfer 5.78 mm vs 29.07 (GarmentImage) / 35.07 (GarmentX) / 108.22 (SewFormer); 2D IoU 86.34% vs 58.50%; Stitch Acc 98.48% vs 38.81% (GarmentX), 0.04% (SewFormer).
- Table 2: Success Rate 99.2% (ours) vs 95.3% (GarmentX), 81.2% (SewFormer), 4.7% (GarmentImage); 3D Chamfer 6.31 mm vs 68.62 / 666.77 / 139.49; LGM 26.79 mm (no pattern).
- Sec. 5.2: JSON validity 100%; strict no-repair simulator-ready 95.31%; after deterministic repair 99.2%.
- Sec. 5.2: without back view → 12.23 mm, 85.14% stitch, 97.78% success; inconsistent back view → 31.35 mm, 50.57%, 66.18%.
- Table 3: N_s=8 curved-only best (5.78/6.31); all-edges sampling worse (7.21/7.89).
- Table 4: 4B LoRA 2D Chamfer 26.82 vs 4B full 13.57 vs 8B full 12.38; 3D Chamfer 72.35 → 14.47.
- Sec. 5.4: 40 edits (scale 0.7–1.2×, curve adjust, component removal, sleeve spread +10/+20 cm), 100% draping success.
- Sec. 3.5: quantisation error ε < 0.04 mm; ~10K tokens per garment. Sec. 6: topology range 2–37 panels.

## 7. Relevance to OUR idea
- Seam-length equality / symmetry / darts / ease at generation time: NOT enforced. Stitch pairs are explicit indices but the two edges' lengths are independently predicted numbers; repair is post-hoc ("merging short collinear edges, removing invalid panels, and validating stitch references"). No symmetry primitive, no dart primitive, no ease parameter. Their own breakdown says residual failures are "seam and topology inconsistencies" — exactly what a constraint solver removes.
- Validity/sewability/editing/manufacturing/CAD: validity = passes Warp simulation; editing = edit JSON fields, re-run the same decoder (no re-solve; e.g. scaling one panel does not update its stitched neighbour). Manufacturing/CAD export not discussed.
- Sentences supporting our gap: "Future work includes reducing seam and topology failures directly during generation" (Sec. 6). "Strict no-repair failures are dominated by seam and topology inconsistencies and degenerate triangles rather than syntax errors." (5.2). Also P2: GarmentCode "remains fundamentally template-driven".
- Sentences threatening novelty: "elevating sewing structure as a first-class target for generative modeling" and "lightweight deterministic validity handling, without optimization-based refinement or manual cleanup" (abstract) — they already claim a VLM → structured language → deterministic decode → simulate pipeline with editing. Our differentiation must be: constraints are satisfied by construction (solver), not repaired; edits propagate through constraints; valid without a 95%→99% repair step; and sewability metrics beyond "the simulator ran".

## 8. Reusable sentence skeletons
1. "[Camp A] capture [property 1] but lack [property 2]; while [camp B] are [property 2] but constrained by [limitation]. This reveals a fundamental [X] gap between [goal 1] and [goal 2]."
2. "Bridging this gap calls for a representation that combines [rigor of A] with [flexibility of B], while remaining [learnable / compatible with C]."
3. "Rather than treating [objects] as [old framing], X reframes [objects] as a [adjective], [adjective], and [adjective] [new framing]."
4. "Representation-wise, … Algorithm-wise, we formulate [task] as the problem of generating a [representation] configuration."
5. "[Component] are structured as explicit [pairwise correspondences], rather than being inferred heuristically."
6. "These steps are rule-based sanitation rather than optimization-based refinement or manual correction."
7. "We further measure [reliability] before and after [step]: the raw [rate] is A%, the strict no-repair rate is B%, and the final rate after [step] is C%."
8. "Our current evaluation covers an empirical range of [N–M]; [harder regime] may require [future mechanism]."
