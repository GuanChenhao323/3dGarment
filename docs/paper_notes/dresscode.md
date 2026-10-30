# DressCode — writing-structure analysis

## 0. Metadata
- Title: DressCode: Autoregressively Sewing and Generating Garments from Text Guidance
- Authors: Kai He (first) … Lan Xu (last; corresponding with Jingyi Yu, Lingjie Liu). ShanghaiTech / Deemos / UPenn.
- Venue: ACM Trans. Graph. 43(4), Art. 72, SIGGRAPH 2024. arXiv:2401.16465v4.
- One-line: a GPT-style decoder (SewingGPT) that autoregressively emits quantized sewing-pattern tokens from CLIP text embeddings, plus a fine-tuned Stable Diffusion for tile-based PBR textures, wrapped by GPT-4 into a chat-like garment design agent.

## 1. Abstract — sentence by sentence
- S1 [context: why garments matter] "Apparel's significant role in human appearance underscores the importance of garment digitalization for digital human creation."
- S2 [adjacent progress] "Recent advances in 3D content creation are pivotal for digital human creation."
- S3 [gap, one clause] "Nonetheless, garment generation from text guidance is still nascent."
- S4 [we introduce X + audience/impact] "We introduce a text-driven 3D garment generation framework, DressCode, which aims to democratize design for novices and offer immense potential in fashion design, virtual try-on, and digital human creation."
- S5 [component 1 / how] "We first introduce SewingGPT, a GPT-based architecture integrating cross-attention with text-conditioned embedding to generate sewing patterns with text guidance."
- S6 [component 2 / how] "We then tailor a pre-trained Stable Diffusion to generate tile-based Physically-based Rendering (PBR) textures for the garments."
- S7 [what it enables, interaction] "By leveraging a large language model, our framework generates CG-friendly garments through natural language interaction."
- S8 [applications] "It also facilitates pattern completion and texture editing, streamlining the design process through user-friendly interaction."
- S9 [vision] "This framework fosters innovation by allowing creators to freely experiment with designs and incorporate unique elements into their work."
- S10 [evidence] "With comprehensive evaluations and comparisons with other state-of-the-art methods, our method showcases superior quality and alignment with input prompts."
- S11 [evidence 2 + practical utility] "User studies further validate our high-quality rendering results, highlighting its practical utility and potential in production settings."

Logic chain: apparel matters for digital humans → text-to-3D progressing but garments "still nascent" → DressCode (democratize) → SewingGPT (patterns) + SD-PBR (textures) → LLM wrapper gives natural-language interaction + completion/editing → SOTA comparison + user study.

Note the unusually short gap statement (one sentence, "still nascent") — the paper leans on being "first" rather than on a technical failure of prior work.

## 2. Introduction — paragraph by paragraph
- P1 — "Apparel substantially influences the appearance of us humans, and hence garment digitalization has emerged as a vital component of digital human creation." Sets up the ideal tool: customizable garment traits (patterns, styles, materials) and convenience "as simple as chatting with AI agents like ChatGPT." [background + importance + desiderata]. Transition: "Recent years have witnessed…"
- P2 — "Recent years have witnessed tremendous progress in text-driven asset generation, triggered by the large-scale language models." Lists text-to-X successes (images, objects, hair, face/body), then "What is still missing is the garment." Argues naive mesh/neural-field generation is "incompatible with digital garment production workflow." [prior approach A (general text-to-3D) and its limit]. Transition: "In contrast, for our graphics community,…"
- P3 — "In contrast, for our graphics community, the dominant representation of garments is sewing patterns, which facilitates both physical simulation and animation in a CG-friendly fashion." Traces sewing-pattern work from early partial modules → datasets → point-cloud/image reconstruction; "However, they largely overlook the generation through more natural language interactions, let alone handling the vivid generation with desired texture patterns." Then argues the benefit of text for novices and diversity. [prior approach B and its limit + why text matters]. Transition: "In this paper, we propose…"
- P4 — "In this paper, we propose DressCode, a 3D garment generation framework that generates high-quality garments via natural language interaction." Refers to Fig. 1; outputs integrate with CG pipelines. [our method, high level]
- P5 — "Notably, the garments' highly symmetric and structured nature, with uniform panels and stitching, leads to convenient conversion from sewing patterns to discrete 'codes.'" Key insight → SewingGPT: quantization, decoder-only Transformer, CLIP conditioning, GPT-4V captions on Korosteleva & Lee dataset. [key insight + method component 1]. Transition: "To achieve high-quality garment rendering, we progressively…"
- P6 — "To achieve high-quality garment rendering, we progressively tailor a pre-trained Stable Diffusion model to generate tile-based Physically-based Rendering (PBR) textures from text prompts." U-Net fine-tune for diffuse, VAE decoders for normal/roughness; then demos (conversational agent, completion, texture editing). [method component 2 + what it enables]. Transition: "To summarize, our main contributions include:"

Contributions (verbatim):
- "We propose a first text-driven garment generation pipeline with high-quality garment sewing patterns and physically-based textures."
- "We introduce a novel generative paradigm for sewing patterns as a sequence of tokens, achieving high-quality autoregressive generation via text guidance."
- "We tailor a diffusion model for vivid texture generation of garments from text prompts and showcase interaction-friendly applications for garment generation, completion, and editing."

Intro logic chain: garments vital for digital humans + want ChatGPT-like convenience → text-to-3D booming but garments missing; meshes/NeRF incompatible with production → sewing patterns are the CG-native representation, but existing pattern methods ignore text and textures → DressCode → insight: structured panels ≈ discrete codes ⇒ language model → + PBR texture diffusion → applications → 3 contributions.

## 3. Related work
Two run-in (paragraph-headed, not numbered) subsections:
1. "Garment Sewing Pattern Modeling." Opens: "Sewing pattern representation is vital for garment modeling." Grouped chronologically/by task: reconstruction, generation, draping, editing → early database search → parametric patterns optimized from images → deep learning shape space → surface flattening → "Recently, some work … adopt data-driven approaches" (NeuralTailor, Sewformer, GarmentCode DSL, DiffAvatar). Closing positioning: "While these solutions yield notable results, a gap persists in user-friendliness and practicality compared to direct communication of outcomes through natural language. Furthermore, prior studies have largely overlooked generating garment color, texture, and material…"
2. "Text-to-3D Generation." Opens: "Recent breakthroughs in the text-to-image domain have enhanced interest in text-guided 3D content generation." Grouped by technique: CLIP-guided → SDS → mesh reps → texturing → multi-view diffusion → single-image distillation → autoregressive mesh (PolyGen, MeshGPT). Closing: "These 3D outputs, mostly mesh-based or derived from implicit fields, lack adaptability for fitting different bodies and layering multiple garments… resulting in poor topology challenging for subsequent CG processing."

Pattern: each subsection ends with a two-sentence deficiency verdict rather than an explicit "Unlike X, we…".

## 4. Method
- Overview (Sec. 3 opening): "Inspired by powerful language generative models, we introduce SewingGPT, a GPT-based autoregressive model for sewing pattern generation with text prompts. We first convert sewing pattern parameters into a sequence of quantized tokens and train a masked Transformer decoder, integrating cross-attention with text-conditioned embeddings." No figure reference in the overview sentence itself (Fig. 2 caption carries the overview). Previews order: quantize → train → autoregressively generate → de-quantize.
- Subsections: 3.1 Sewing Pattern Quantization (Pattern representation; Quantization) · 3.2 Generation with Autoregressive Model (Conditional Generation with Text Prompts) · 3.3 Implementation Details (Dataset; Training) · 4 Customized Garment Generation: 4.1 PBR Texture Generation (Latent Diffusion Finetuning; VAE Finetuning) · 4.2 Customized Generation through User-friendly Interaction (Guided by natural language; Multiple garments draping; Pattern Completion; Texture Editing).
- Representation introduction (example): "Each sewing pattern includes N_P panels {P_i} and stitching information S. Each panel P_i forms a closed 2D polygon with N_i edges {E_i,j}." Then per-edge 4-tuple (v_x, v_y, c_x, c_y), per-panel (R_i ∈ SO(3), T_i ∈ R^3), per-edge stitch tags S_i,j ∈ R^3 and binary flags U_i,j. Pattern: inherit the representation from a prior dataset, define hierarchically pattern → panel → edge → stitch.
- Formula motivated-then-stated: "Specifically, for panel P_i, we model all parameters as discrete variables by multiplying predefined constants C_E, C_R, C_T, C_S by edge vectors, rotation, translation, and stitching feature vectors respectively… Overall, we can represent the quantization process as T(P_i, S) = C_E{E_i,j} ⊕ C_R R_i ⊕ C_T T_i ⊕ C_S{S_i,j} ⊕ {U_i,j} (1)". Sequence length L_t = (8K+7)N_P stated as a consequence.
- Design justification: "We carefully select these constants to offer a good trade-off between maintaining the fidelity of sewing patterns and managing the vocabulary size." Also: "Owing to the uniformity of token counts for each panel, inserting padding tokens between panels is not required." And on the triple embedding: "Inspired by PolyGen [Nash et al. 2020], we design the triple embedding for each input token…" — justification by precedent plus ablation (Sec. 5.2).

## 5. Evaluation design
- Metrics: CLIP score (15 garments per method, rendered with textures); Runtime; characteristic checklist (PBR texture / texture editing / draping) in Table 1; user-study preference (Table 2, numbers only in figure).
- Baselines: sewing pattern — NeuralTailor* (fed Surf-D meshes) and Sewformer* (fed DALLE-3 images); text-to-3D — Wonder3D* (DALLE-3 image), RichDreamer; Parametric Templates (GPT-4 fills Korosteleva & Lee template parameters) in Sec. 5.4.
- Dataset: Korosteleva & Lee 2021 (~19,264 samples, 11 categories, GPT-4V captions, ~90/10 split).
- User study: 20 prompts × 3 methods, shuffled; 30 users pick best on two criteria: "conformity to the captions of prompt texts regarding garments' shape and texture, and the visualized quality and fidelity of the rendered garments."
- Validity/simulation success: none defined. Validation (5.3) is qualitative: holdout prompts vs dataset references, one in-the-wild Deep Fashion3D image captioned by GPT-4V. Marvelous Designer load-and-animate used as a qualitative sanity check.
- Ablation: triple embedding (w/o pos & w/o param → w/o pos → full), qualitative only (Fig. 12).

## 6. Numbers and claims worth citing
- CLIP score: Wonder3D* 0.302, RichDreamer 0.324, Ours 0.327 (Table 1).
- Runtime: Wonder3D* ~4 min, RichDreamer ~4 h, Ours ~3 min; ~1 min for sewing pattern alone (Table 1, Sec. 5.1).
- Dataset: ~19,264 samples, 11 categories (Sec. 3.3).
- K = 14 max edges/panel, max 1500 tokens, 24-layer decoder, all embeddings 512-d, C_E=50, C_R=C_T=C_S=1000, C=1000; Adam lr 1e-4, batch 4, single A6000 for 30 h (Sec. 3.3).
- User study: 20 prompts, 30 users (Sec. 5.5); Table 2 values not in text.
- Limitations: cannot produce multi-layer garments ("hoodie jacket with a pocket"), "one-shoulder dress" → two-shoulder, "dress with a hood" → hoodie jacket (Sec. 5.6, Fig. 16).
- Simulator: Qualoth; sequential inside-out multi-garment draping (Sec. 4.2).

## 7. Relevance to OUR idea
- Constraint enforcement at generation time: none. Seam-length equality, symmetry, darts and ease are not modelled; stitching is recovered post hoc by comparing learned stitch tags ("we filter out free and connected edges with stitch flags and then compare the stitch tags of all pairs of connected edges"). Panel geometry is quantized Bezier edges with no coupling across panels.
- Validity/sewability: never measured. Failure analysis of baselines is phrased qualitatively: "distorted panels and fail to be stitched together"; "irregular and distorted panels, as well as poor garments after stitching." Our gap statement can reuse this vocabulary and point out that no quantitative sewability metric is reported.
- Editing: pattern completion (autoregressive infill) and texture editing only; no geometric editing of a generated pattern. Manufacturing/CAD export: garments "seamlessly integrate into industrial software" (Marvelous Designer) for animation — i.e. simulation-ready, not production-pattern-ready.
- Supports our gap: "Notably, the garments' highly symmetric and structured nature, with uniform panels and stitching, leads to convenient conversion from sewing patterns to discrete 'codes.'" — they observe the structure but exploit it only as a tokenization convenience, not as a constraint. Also: "One limitation is that the current sewing pattern dataset limits the generation of multi-layered garments… It underscores the importance of dataset expansion to include more complex stitching relationships."
- Threat to novelty: Sec. 5.4 already tries "Parametric Templates" via GPT-4 filling template parameters and argues SewingGPT "is more adaptable to the diverse categories of data, as it does not require selecting pre-defined templates." We must argue that constraint graphs are not templates (open topology, harvested constraints, VLM-proposed geometry).

## 8. Reusable sentence skeletons
1. "[Domain object]'s significant role in [broader goal] underscores the importance of [task] for [application]."
2. "Recent years have witnessed tremendous progress in [adjacent field], triggered by [enabler]. … What is still missing is [our object]."
3. "Moreover, naively applying [general method] for [our category] is suboptimal since they [produce representation] that are incompatible with [production workflow]."
4. "In contrast, for our [community], the dominant representation of [object] is [representation], which facilitates both [benefit 1] and [benefit 2]."
5. "However, they largely overlook [capability A], let alone [capability B], which could significantly speed up [stage] of [workflow]."
6. "Notably, the [object]'s highly [structured property] leads to convenient conversion from [representation] to [computational form]. To this end, inspired by [paradigm], we introduce [NAME], a [architecture] for [task]."
7. "While these solutions yield notable results, a gap persists in [quality X] compared to [alternative]. Furthermore, prior studies have largely overlooked [Y], essential for [Z]."
8. "Although our method does not optimize [for metric], our model achieves the highest [metric], demonstrating the effectiveness of our method."
