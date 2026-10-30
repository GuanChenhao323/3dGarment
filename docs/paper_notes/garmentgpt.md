# GarmentGPT — writing-structure analysis

Status: FULL structure (ICLR 2026 camera-ready PDF read via a summarising fetcher from a third-party mirror; OpenReview itself blocked). Verbatim quotes were capped at ~100 characters by the fetch tool; truncated quotes end with "…" plus a paraphrase. Two fetches split the intro differently (PDF column breaks); the 5-paragraph split below is the more careful one. Re-check wording against the PDF before quoting externally. No arXiv version exists as of Oct 2026.

## 0. Metadata
- Title: GarmentGPT: Compositional Garment Pattern Generation via Discrete Latent Tokenization
- Authors: Fangsheng Weng (first) … Xiaoguang Han (last). ChimerAI-MMLab / CUHK-Shenzhen.
- Venue: ICLR 2026 (poster). OpenReview id XzXKnazRBF. Code: github.com/ChimerAI-MMLab/Garment-GPT; weights: huggingface.co/ChimerAI/GarmentGPT
- One line: an RVQ-VAE tokenises each GarmentCode edge curve (and each panel's rotation–translation) into discrete codebook indices; a fine-tuned VLM (LLaVA-1.5-7B / Qwen-2.5-VL) autoregressively emits a hierarchical token sequence (garment → panels → pose, edges → stitches); plus a 1M-image synthetic-to-real dataset (RG-1M), a texture set (RGT-164K) and a benchmark (RG-Bench).

## 1. Abstract — sentence by sentence (11 sentences)
- S1 [context] "Apparel is a fundamental component of human appearance, making garment digitalization critical for di…gital humans."
- S2 [the bottleneck] "However, sewing pattern creation traditionally relies on the intuition and extensive experience of skilled artisans."
- S3 [consequence] "This manual bottleneck significantly hinders the scalability of digital garment creation."
- S4 [two prior camps, one limit each] "Existing generative approaches either operate as data replicators without intrinsic understanding of…" garment construction (diffusion) or struggle to regress raw coordinates (VLMs).
- S5 [we present X, "first"] "We present GarmentGPT, the first framework to operationalize latent space generation for sewing patterns."
- S6 [mechanism 1] "Our approach introduces a novel pipeline where a RVQ-VAE tokenizes continuous pattern boundary curve…s into discrete codebook indices."
- S7 [mechanism 2 + what it buys] "A fine-tuned Vision-Language Model then autoregressively predicts these discrete token sequences ins…tead of regressing coordinates", enabling compositional reasoning.
- S8 [conceptual framing] "This paradigm shift aligns generation with the knowledge-driven, symbolic reasoning capabilities of…" LLMs.
- S9 [data contribution] "To address the data bottleneck for real-world applications, we develop a Data Curation Pipeline that…" synthesises 1M+ photorealistic images paired with GarmentCode, plus the Real-Garments Benchmark.
- S10 [results] "Experiments demonstrate that GarmentGPT significantly outperforms existing methods on structured dat…a" — 95.62% Panel Accuracy, 81.84% Stitch Accuracy.
- S11 [code] "Code is available at https://github.com/ChimerAI-MMLab/Garment-GPT."

Logic chain: apparel matters → manual artisan bottleneck → hinders scale → diffusion = replicators, VLMs = bad regressors → first latent-space generation for patterns → RVQ-VAE tokens → VLM predicts tokens (compositional) → aligns with symbolic reasoning → data pipeline + benchmark → numbers.

## 2. Introduction — paragraph by paragraph
- P1. First sentence: "The emerging fields of digital humans, virtual reality, and e-commerce have spurred immense demand for…" high-fidelity digital clothing. Content: patterns are the blueprint of shape/fit/style; creation is manual and expert-driven. Function: background + importance + bottleneck. Transition: P2 "Early attempts ranged from …".
- P2. First sentence: "Early attempts ranged from rule-based systems to deep learning models reconstructing patte…rns from 3D scans or images." Content: "Recent approaches fall into two paradigms, both operating in 'raw data space' without high-…level reasoning." → "First, generative models like diffusion (Liu et al., 2025) excel at learning distributions…" but lack construction understanding — "data replicators" → "Second, Vision-Language Models (VLMs) (Bian et al., 2025; Nakayama et al., 2025) face a cr…itical mismatch": reasoning engines forced to regress floats, errors accumulate. Function: prior approach A (diffusion, i.e. SewingLDM) and limit; prior approach B (ChatGarment, AIpparel) and limit; shared root cause = "raw data space". Transition: P3 "Our work is inspired by a paradigm shift …".
- P3. First sentence: "Our work is inspired by a paradigm shift seen in other domains, most notably the success o…f Latent Diffusion Models." Content: "Instead of operating directly in the high-dimensional, raw data space, we first map the pr…oblem into a compact, semantic space" → "The key insight is that sewing patterns, like other structured geometric data (Chen et al.…), have an inherently discrete structure" suited to VQ → discretisation precedents → "We present GarmentGPT, the first framework operationalizing latent space generation for sewing patterns." → RVQ-VAE tokens = reusable parts (panels, curves, seams) → VLM predicts tokens → "This paradigm shift aligns generation with the knowledge-driven, symbolic reasoning capabi…lities of LLMs." Function: analogy → key insight → our method. Transition: P4 "Meanwhile, a major bottleneck …".
- P4. First sentence: "Meanwhile, a major bottleneck for practical garment generation applications is the lack of…" large-scale real-photo/pattern pairs. Content: "This data gap prevents training models for practical use cases involving real photo inputs." → "To address this critical challenge, we propose a novel data curation pipeline that leverag…es automatic pose and appearance editing" → RG-1M (>1M pairs) → RGT-164K textures → RG-Bench. Function: second problem (data) + second contribution. Transition: P5 "In summary, our main contributions are as follows:".
- P5. Contributions (four bullets, truncated verbatim):
  1. "We introduce GarmentGPT, a novel generative pipeline built upon Residual Vector Quantization (RVQ)…" that recasts pattern generation as a compositional latent-space task producing editable patterns from multimodal inputs.
  2. "We propose a novel Data Curation Pipeline and introduce two foundational datasets synthesized through…" automated pose/appearance editing: RG-1M and RGT-164K.
  3. "We establish RealGarment-Bench (RG-Bench), the first comprehensive benchmark for evaluating garment…" generation from real photos on visual fidelity and structural accuracy.
  4. "Extensive experiments demonstrate our approach significantly outperforms existing methods across…" all metrics, SOTA on real-photo generation.

Intro logic chain: demand → patterns = blueprint, manual → two paradigms both in "raw data space" (diffusion replicates; VLMs regress badly) → analogy to LDM: move to a compact discrete space → insight: patterns are inherently discrete → GarmentGPT (RVQ-VAE + VLM) → separate data bottleneck → pipeline + datasets + benchmark → four contributions.

Writing lesson: the paper names a shared root cause for two otherwise different prior camps ("raw data space"), then imports a well-known paradigm shift from another field as the fix. The method and the data problem are kept in separate paragraphs with "Meanwhile," so each gets its own contribution bullet.

## 3. Related work
Subsections: 2.1 Digital Garment Design; 2.2 Structured Data Generation; 2.3 Sewing Pattern Generation.
- 2.1 opens: "Digital garment design spans multiple paradigms." Grouped by output: image-based (no structure), 3D synthesis (no panels/stitches/constraints), structured pattern representations (manufacturing-suited). Closing: "Our work advances this paradigm via a novel discrete tokenization scheme that preserves structural…" integrity.
- 2.2 opens: "Fine-tuning pre-trained foundation models is the de facto standard for domain adaptation." Grouped: PEFT in NLP; VLMs for structured outputs (meshes, skeletons, vector graphics, CAD); codebook methods. Closing: "However, garment patterns pose unique challenges: VLM token limits conflict with the need for…" precise geometry and topology, motivating a pattern-specific tokenisation.
- 2.3 opens: "Large-scale datasets like CLOTH3D (Bertiche et al., 2020), GarmentCode (Korosteleva et al., 2024)…" enabled learning. Grouped into three families: optimisation-based (costly simulation), autoregressive transformers (slow, error propagation), feed-forward diffusion (efficient, imprecise geometry). Closing: "This precision-efficiency trade-off motivates our approach."

## 4. Method
- 3.1 Overview opens: "Our garment pattern generation methodology, as shown in Fig. 2, comprises two fundamental…" modules: (then a colon list). Second sentence: "We encode edges into discrete index representations through residual vector quantization…" with codebooks for reconstruction. References Fig. 2. Preview order: quantisation module (edge + panel positioning) → VLM sequence generation/editing module → pattern matching/decoding.
- Subsections: 3.1 Overview; 3.2 VLM Backbone and Training Strategy; 3.3 Quantization of Sewing Patterns; 3.4 Tokenization; 3.5 Loss Function. Then 4 Data Curation Pipeline; 5 Experiments.
- Definition introduced (3.3): "Sewing patterns consist of multiple panels with unique identifiers, spatial positioning (translation…" and rotation), and edges of four geometric types (line, quadratic/cubic Bézier, arc), each edge sampled at N points and encoded by a small ResNet.
- Formula motivated-then-stated (3.4): "To this end, we have designed a specialized garment pattern topological representation framework…" → the special-token set T (Eq. 1): ⟨SoG⟩/⟨EoG⟩, ⟨SoP⟩/⟨EoP⟩, ⟨SoL⟩/⟨EoL⟩ (pose), ⟨SoE⟩/⟨EoE⟩, ⟨SoS⟩/⟨EoS⟩ (stitching), ⟨ESEG⟩ edge separator; sequence ordered like a syntax tree: garment → size → panels (id, pose, ordered edges) → stitches (edge pairs, e.g. right_btorso edge 4 ↔ left_btorso edge 4).
- Design choice justified (3.3): "To maintain representational purity, edges and RT (rotation-translation) parameters use separate…" encoder–decoders and codebooks so geometry and pose do not interfere. Vocabulary expansion: codebook indices 0–1023 + topology tokens as learnable embeddings.
- 3.5 losses: RVQ-VAE = CE on edge type + L2 on endpoints + type-specific control-point/radius/arc-flag loss + commitment; VLM = standard next-token CE.

## 5. Evaluation design
- Section 4 Data Curation: textures from DeepFashion/DTD/etc. via Grounded-SAM + FabricDiffusion (RGT-164K); AMASS poses interpolated from A-pose; GarmentCode + ContourCraft simulation; keyframes → Qwen-image-edit photorealism; filters: detached garments, VLM plausibility, garment-mask IoU < 50% of body. Validation of realism via a user study (appendix A.2).
- 5.1 setup: RVQ-VAE 8-layer ResNet, 32 samples/curve, 1024-entry codebook, ~35M curve segments; VLM fine-tuned 18 epochs; context 4096 (LLaVA) / 16384 (Qwen).
- Datasets: GarmentCode Dataset (structured comparison); Real-Garments Benchmark (>2,000 photorealistic images with GT GarmentCode).
- Baselines: ChatGarment, AIpparel (tables); SewFormer (qualitative only).
- Metrics (exact): Panel Accuracy, Edge Accuracy, Stitch Accuracy ("Structural Accuracy is measured by Panel Accuracy, Edge Accuracy, and Stitch Accuracy." — no formal definition given); Geometric Error = "L2 distance for Panel Vertices", midpoints, rotation, translation; "Vertex Accuracy @ X mm" defined ("percentage of vertices within a specified millimeter tolerance") but not tabulated.
- Validity / simulation success: NONE reported. No simulation failure rate, no Chamfer on draped meshes, no sewability check, no user study on outputs. Fig. 4 has a "Validity Detection" box but it is a dataset-filtering step. The paper has no limitations section (per the camera-ready text; a third-party summary lists token limits, autoregressive slowness, and coarse body fit as author-stated limitations — unverified).
- Ablations: number of residual quantisers Q ∈ {1,3,5,8} (Table 3); input modality (text / image / image+text / editing); backbone (LLaVA-1.5-7B vs Qwen 3B/7B/32B).

## 6. Numbers and claims worth citing
- Table 1 (GarmentCode): GarmentGPT (LLaVA, image+text) Panel 95.62 / Edge 90.48 / Stitch 81.84; image-only 93.53 / 89.75 / 80.98; text-only 64.03 / 76.71 / 53.16; editing 93.80 / 94.62 / 92.95. AIpparel 78.92 / 74.31 / 56.57; ChatGarment 60.22 / 42.12 / 49.21.
- Table 1 geometric: vertex L2 18.43 (ours) vs 25.55 (AIpparel) vs 30.15 (ChatGarment); rotation 0.59 vs 3.87 vs 10.51; translation 3.05 vs 5.22 vs 10.03 (units unstated).
- Qwen backbones: Panel 85.56 (3B) / 90.31 (7B) / 91.05 (32B) — LLaVA-1.5-7B is best overall.
- Table 2 (Real-Garments Bench): ours image+text 90.84 / 85.92 / 77.56 vs AIpparel 38.76 / 41.25 / 27.34, ChatGarment 25.34 / 17.82 / 18.45; text claims ~95% retention vs structured data and 2.3× Panel Accuracy over best baseline.
- Table 3 (RVQ depth): Q=1→8: total loss 3.72→0.08, vertex loss (×10⁻³) 5.9→0.05, curve accuracy 93.3%→99.8%.
- Data: RG-1M >1M pairs; RGT-164K textures; RG-Bench >2,000 images; codebook 1024; 32 samples per curve.
- Conclusion claim: "enabling manufacturing-ready pattern generation from casual photos."

## 7. Relevance to OUR idea
- Seam-length equality / symmetry / darts / ease at generation time: NOT enforced. Each edge is an independently decoded codebook entry (quantised curve), so two stitched edges can decode to different lengths; stitches are explicit edge-pair tokens but nothing checks geometric compatibility. Symmetry only appears implicitly via GarmentCode's mirrored panel names (right_/left_). No darts, no ease.
- Validity/sewability/editing/manufacturing/CAD: "manufacturing-ready" is claimed in the conclusion and 2.1 but never measured (no simulation success, no sewability). Editing = instruction-conditioned sequence rewriting (e.g. swap a sleeve-type token), measured only by structural accuracy of the edited sequence (92.95% stitch). Output is GCD-format JSON (GarmentCode dataset format), not CAD.
- Sentences supporting our gap: "Second, Vision-Language Models … face a critical mismatch" — reasoners forced to regress raw floats where errors accumulate (P2); 2.2: "VLM token limits conflict with the need for…" precise geometry and topology; 2.3: "This precision-efficiency trade-off motivates our approach." All three argue that raw coordinates are the wrong output space for a VLM — same premise as ours, but their fix (quantise geometry) still leaves constraints implicit, whereas ours makes the VLM output the constraints and lets a solver own the numbers.
- Sentences threatening novelty: "the first framework to operationalize latent space generation for sewing patterns" and "enabling higher-level compositional reasoning" — they own "compositional / symbolic" framing; our proposal should avoid claiming "first symbolic/compositional" and instead claim "first sewable-by-construction via constraint solving" with a measured validity metric that GarmentGPT lacks entirely.

## 8. Reusable sentence skeletons
1. "However, [artifact] creation traditionally relies on the intuition and extensive experience of skilled [experts]. This manual bottleneck significantly hinders the scalability of [field]."
2. "Existing generative approaches either operate as [failure-mode A] without intrinsic understanding of [domain principle], or struggle to [failure-mode B]."
3. "Recent approaches fall into two paradigms, both operating in '[shared root cause]' without [missing capability]. First, … Second, …"
4. "Our work is inspired by a paradigm shift seen in other domains, most notably the success of [famous method]. Instead of operating directly in [raw space], we first map the problem into [better space]."
5. "The key insight is that [our objects], like other structured [data], have an inherently [discrete / constrained] structure that [tool] can capture."
6. "This paradigm shift aligns generation with the [knowledge-driven, symbolic] reasoning capabilities of [models]."
7. "Meanwhile, a major bottleneck for practical [application] is the lack of [data]. This data gap prevents … To address this critical challenge, we propose …"
8. "To maintain representational purity, [component A] and [component B] use separate [encoders/codebooks], avoiding [crosstalk]."
