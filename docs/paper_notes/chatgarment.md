# ChatGarment — writing-structure analysis

## 0. Metadata
- Title: ChatGarment: Garment Estimation, Generation and Editing via Large Language Models
- Authors: Siyuan Bian (first) … Yao Feng (last; also Cewu Lu, Michael J. Black). MPI-IS / SJTU / EPFL / Westlake / ETH / Mila / Meshcapade / Stanford.
- Venue: CVPR 2025. arXiv:2412.17811v3. chatgarment.github.io
- One-line: fine-tune LLaVA (LoRA + numeric projection head) to emit a GarmentCode JSON from image and/or text, so one VLM does reconstruction, text-to-pattern generation and instruction-based editing; introduces GarmentCodeRC (richer + cleaner GarmentCode) and a 40K-garment / 1M-image synthetic dataset.

## 1. Abstract — sentence by sentence
- S1 [we introduce X that does A, B, C from inputs] "We introduce ChatGarment, a novel approach that leverages large vision-language models (VLMs) to automate the estimation, generation, and editing of 3D garments from images or text descriptions."
- S2 [contrast with prior + capability list] "Unlike previous methods that struggle in real-world scenarios or lack interactive editing capabilities, ChatGarment can estimate sewing patterns from in-the-wild images or sketches, generate them from text descriptions, and edit garments based on user instructions, all within an interactive dialogue."
- S3 [downstream utility] "These sewing patterns can then be draped on a 3D body and animated."
- S4 [mechanism] "This is achieved by finetuning a VLM to directly generate a JSON file that includes both textual descriptions of garment types and styles, as well as continuous numerical attributes."
- S5 [mechanism 2 / decoder] "This JSON file is then used to create sewing patterns through a programming parametric model."
- S6 [supporting contribution: representation refinement] "To support this, we refine the existing programming model, GarmentCode, by expanding its garment type coverage and simplifying its structure for efficient VLM fine-tuning."
- S7 [supporting contribution: data] "Additionally, we construct a large-scale dataset of image-to-sewing-pattern and text-to-sewing-pattern pairs through an automated data pipeline."
- S8 [evidence + impact] "Extensive evaluations demonstrate ChatGarment's ability to accurately reconstruct, generate, and edit garments from multimodal inputs, highlighting its potential to simplify workflows in fashion and gaming applications."
- S9 [release] "Code and data are available at …"

Logic chain: (no context sentence) we present X → unlike prior (not robust / no editing), X does estimate+generate+edit in dialogue → drape & animate → how: VLM → JSON → GarmentCode → enabling pieces: GarmentCodeRC + dataset → evaluation + release.

Notable: the abstract starts directly with "We introduce" and buries the gap inside S2's "Unlike …" clause — a CVPR-style, capability-first abstract.

## 2. Introduction — paragraph by paragraph
- P1 — "Imagine seeing a photo of someone in a nice looking outfit that you would like for yourself or your 3D avatar." Scenario → goal (photo → pattern → language edit → drape/animate), Fig. 1; contrasts with the traditional artist workflow; "exploits large vision-language models (VLMs) for the first time to democratize the capture and design of clothing." [vision/scenario + importance]. Transition: "Recent work explores…"
- P2 — "Recent work explores the generation or estimation of 3D clothing using text and/or images as input [6, 8, 21, 44]." Lists 3D reps (mesh, point cloud, UDF/SDF); "We observe, however, that most clothing is designed and manufactured using 2D patterns, and posit that this is a more natural representation." Then: sewing-pattern methods exist but "mapping images or text to sewing patterns remains challenging due to limited training data, leading to poor generalization," and "also does not support interactive editing." Then "Fortunately, recent work, such as GarmentCode, provides a programmatic framework…" ending with the gap: "However, to date, there is no automated method to directly extract a GarmentCode representation (JSON file) from an image or text description." [prior A (free-form) limit → prior B (pattern nets) limits → enabler → precise gap]. Transition: "Our observation is that…"
- P3 — "Our observation is that a JSON file resembles natural language, making it suitable for interpretation by large language models (LLMs)." VLMs understand garment concepts; if they can emit GarmentCode they can generate patterns, and text editing/dialogue follow. [key insight]. Transition: "Specifically, we introduce…"
- P4 — "Specifically, we introduce ChatGarment, a method that finetunes a VLM to take text queries, optionally with images, as input and outputs a JSON garment file." Describes JSON content, <ENDS> token + MLP for numbers (inspired by ChatPose), LoRA; GarmentCodeRC (open-jacket, fewer tokens); automated data pipeline (20K new garments, 1M images, GPT-4o labels). [our method + components]. Transition: "We evaluate ChatGarment across…"
- P5 — "We evaluate ChatGarment across a diverse set of tasks, including those specifically trained for, and novel applications that demonstrate the generalization capabilities of VLMs." Outperforms on Dress4D and CloSE; editing, generation, multi-turn dialogue. [results]. Transition: "We summarize our contributions as follows:"

Contributions (verbatim):
- "A unified model capable of estimating, generating and editing sewing patterns from multimodal inputs."
- "The first approach to leverage VLMs for directly generating JSON files for garment creation."
- "A refined version of GarmentCode that supports more diverse garment types and is optimized for VLM training."
- "An automatic data construction pipeline for generating image-to-sewing-pattern and text-to-sewing-pattern data, along with the release of a large-scale dataset."

Intro logic chain: user scenario (photo → editable pattern) → free-form 3D reps vs. "clothing is designed and manufactured using 2D patterns" → pattern nets: poor generalization, no editing → GarmentCode exists but nobody maps image/text to it → insight: JSON ≈ language, VLMs know garments → ChatGarment (VLM→JSON→GarmentCode) + GarmentCodeRC + data → results → 4 contributions.

## 3. Related work
Run-in headings, two groups:
1. "Garment Creation." Opens: "Most 3D garments have predefined templates (e.g., sewing patterns) and categories (e.g., skirts, shirts, pants, dresses, etc.), but their non-rigid nature makes them highly deformable with dynamic motions." Explicit taxonomy sentence: "Efforts to create 3D garments can be grouped into 'template-based' or 'free-form' methods, based on their 3D representations." Template-based: topological stability but "struggle to accurately model garments that deviate from the predefined templates." Free-form: flexible but "non-garment shapes and floating artifacts," hard to rig/simulate. Then "The sewing pattern is a well-balanced solution – with pre-defined yet flexible templates." Lists MulayCap, ISP, GarmentRecovery, NeuralTailor, Wang et al., SewFormer, DressCode. Closing positioning: "Despite promising results, these approaches are limited to basic sewing patterns, featuring only front and back panels, or constrained by the limited sewing patterns seen in the training data. Additionally, none of the above works have explored using programming parametric sewing patterns, such as GarmentCode, to create more complex garments…"
2. "VLMs for 3D tasks." Opens: "With their broad understanding of the world, LLMs and VLMs are widely used to reason about 3D." Closing: "This motivates us to present ChatGarment, which connects a large language model to GarmentCode, sharing a similar approach to recent strategies [11, 34] by finetuning LLMs." Then a mini-summary of advantages (generalization, diversity, editing, dialogue).

Pattern: dichotomy (A vs B) → "sewing pattern is the balanced middle" → list → "none of the above have X".

## 4. Method
- Overview (3.1 Pipeline): "The goal of ChatGarment is to simplify the workflow of garment creation by automatically estimating, generating, and editing garments from multimodal image and text input. To achieve this, we finetune LLaVA [34], a multimodal large language model f_ϕ." Defines Y_t = f_ϕ(X_q, X_v), JSON J_t ⊂ Y_t, decoder D_g; "This pipeline is illustrated in Fig. 2." Previews: VLM → JSON → GarmentCode → drape.
- Subsections: 3.1 Pipeline (LLM-friendly Rich GarmentCode; LLM for Textual and Numeric Outputs) · 3.2 Automatic Data Construction (Garment Generation, Simulation, and Rendering; GPT-4o Labeling) · 3.3 Training (Loss Function) · 3.4 Multi-turn Dialogue with Multimodal Inputs.
- Representation introduction: "GarmentCode [25] is a programming parametric model that uses a domain-specific language (DSL) for creating 2D sewing patterns, with a hierarchical JSON structure to define garment components and stitching rules." Then the refinement is introduced as two numbered improvements: "First, we modify stitching and panel positioning to better support diverse garment types… Second, we simplify GarmentCode's JSON configuration to better suit LLM training."
- Formula motivated-then-stated: "Previous research [11, 14, 27] has shown that LLMs struggle in predicting continuous and precise numerical values. To overcome this, following ChatPose, we encode these continuous values into language token embeddings and train a projection layer…" → n = g_Θ(H_t^n); loss L = CE(Ŷ_t, Y_t) + λ_n |(n̂ − n)·m| (Eq. 1) with mask m and λ_n = 0.1.
- Design justification (quantified): "The original configuration is redundant, applying the same settings across all garment types. … This adjustment reduces the average language token count from 900 to 350, decreasing ambiguity in LLM training and improving efficiency." Also simulator choice: "We automate garment simulation using ContourCraft [15], chosen for its stability and scalability."

## 5. Evaluation design
- Tasks: 4.1 image-based reconstruction, 4.2 editing, 4.3 text-based generation, 4.4 ablation (backbone, data; in supp).
- Metrics: mean Chamfer Distance (CD ↓), mean F-Score at τ = 0.001 (↑), "stitching failure rate" (↓) — reported in target pose and A-pose for Dress4D; CLIP score for text generation.
- Validity definition (verbatim, closest available): "Also, our algorithm robustly reconstructs garments with no stitching failures. In contrast, DressCode and SewFormer often generate invalid garment panels leading to failed stitching." In data construction: "First, GarmentCode performs a sewing-pattern validation check, ensuring the integrity of panel edges and stitching. Second, we verify simulation results by assessing inter-penetration, and identify garments at risk of slipping off…"
- Baselines: SewFormer, GarmentRecovery (public code), DressCode (GPT-4o caption → DressCode), GPT-4o ICL with Garment Generator templates, LLaVA* (direct numbers, no projection), LLaVA-T (text only), LLaVA-I (image only).
- Datasets: CloSe (145 scans, 18 categories), Dress4D (4 loose outfits, 36 images); editing set 135 manually selected pairs; text generation 150 GPT-4o labels from 85 in-the-wild images.
- Fairness device: "we apply Linear Blend Skinning [1] to re-pose all garments to the ground-truth body shape and pose for fair comparison."
- No user study. Ablations: LLaVA-7B vs 13B (Tab. S10), training data w/o part-level descriptions (Tab. S11).

## 6. Numbers and claims worth citing
- Dress4D (Tab. 1), target pose CD / F / failure: SewFormer 27.06 / 0.55 / 4.3%; DressCode 20.16 / 0.60 / 11.4%; GarmentRecovery 9.69 / 0.55 / –; GPT-4o 11.04 / 0.62 / 0; LLaVA* 5.29 / 0.72; LLaVA-T 6.17 / 0.72; LLaVA-I 4.32 / 0.75; Ours 3.12 / 0.75 / 0 (A-pose Ours 3.06 / 0.78).
- CloSe (Tab. 2): SewFormer 9.70 / 0.708 / 8.33%; DressCode 15.77 / 0.616 / 7.0%; GarmentRecovery 2.39 / 0.785; GPT-4o 3.52 / 0.755 / 0; Ours 2.94 / 0.790 / 0.
- Editing (Tab. 3): SewFormer 28.77 / 0.548; DressCode 10.97 / 0.750; Ours 2.51 / 0.893.
- Text generation CLIP (Tab. 4): DressCode 22.8, Ours 23.7.
- Token count 900 → 350 after JSON cleaning (Sec. 3.1); 76 float values in a JSON (Sec. 3.3).
- Data: 20,000 sampled garments + 20,000 editing garments = 40K, 1M images, 38K SHHQ images labelled; training mix 35/15/15/35% (Sec. S1.2).
- Training: LLaVA-1.5-7B, 2-layer 5120×76 MLP, 40 epochs × 500 steps, AdamW 1e-4, batch 4 × 4 H100 (S1.3).
- Speed (S3.5, A100): LLM decoding 12.1 s, GarmentCode generation 3.5 s, Warp stitching 33.9 s — "The primary bottleneck is the Warp-based sewing pattern stitching."
- Failure: editing skirt length "might unintentionally affect other parts"; GarmentCodeRC "cannot model some specific details such as zippers and pockets" (S4).

## 7. Relevance to OUR idea
- Constraint enforcement: delegated entirely to GarmentCode's procedural program; the VLM never touches panel geometry. Seam equality/symmetry/darts are inherited from the DSL's templates, so they hold only within the template's design space. Key admission: "Although direct edge and stitch prediction offers greater flexibility in theory, our experiments show that it does not enhance reconstruction accuracy. Instead, it increases the likelihood of generating invalid sewing patterns when handling out-of-distribution (OOD) data." — the exact trade-off (flexibility vs validity) our constrained-sketch approach aims to dissolve.
- Validity/sewability: measured as "stitching failure rate" (0% for all JSON-based methods, by construction). Supports our framing that validity is currently achieved by restricting the output space, not by reasoning about seams.
- Editing: text → re-emit entire JSON; failure mode is collateral change ("altering the skirt length might unintentionally affect other parts of the garment"). They propose "a differential CSG optimizer [63] for finer adjustments" — our "edit = re-solve constraint graph" is a concrete answer to this. Manufacturing: "Future directions could include expanding into garment manufacturing design" — unaddressed.
- Supports gap: "Despite promising results, these approaches are limited to basic sewing patterns, featuring only front and back panels, or constrained by the limited sewing patterns seen in the training data." And: "GarmentCodeRC … cannot model some specific details such as zippers and pockets."
- Threatens novelty: "Our observation is that a JSON file resembles natural language, making it suitable for interpretation by large language models" — VLM-emits-structured-garment-program is taken; we must position the constraint graph as a different, open-topology intermediate (not a closed template parameter vector), and emphasize solver-guaranteed validity rather than template-guaranteed validity.

## 8. Reusable sentence skeletons
1. "Imagine [concrete user scenario]. Our goal is to take [input] and convert it into [representation] and then enable the user to [interaction]."
2. "We observe, however, that most [objects] are designed and manufactured using [representation], and posit that this is a more natural representation."
3. "[Prior family] use [representation] for [task], but mapping [input] to [representation] remains challenging due to [cause], leading to [symptom]. These methods also do not support [capability]."
4. "Fortunately, recent work, such as [tool], provides [framework]. However, to date, there is no automated method to directly [bridge input → framework]."
5. "Our observation is that [intermediate] resembles [thing a model is good at], making it suitable for [model]. If we enable [model] to translate its [understanding] into [structured format], then it becomes capable of [task]."
6. "Although [alternative] offers greater flexibility in theory, our experiments show that it does not enhance [metric]. Instead, it increases the likelihood of generating invalid [outputs] when handling out-of-distribution data."
7. "Efforts to [task] can be grouped into '[A]' or '[B]' methods, based on their [criterion]. … [C] is a well-balanced solution – with [property of A] yet [property of B]."
8. "This adjustment reduces [quantity] from [X] to [Y], decreasing [problem] and improving [benefit]."
