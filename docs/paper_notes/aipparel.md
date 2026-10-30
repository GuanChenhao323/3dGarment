# AIpparel — writing-structure analysis

## 0. Metadata
- Title: AIpparel: A Multimodal Foundation Model for Digital Garments
- Authors: Kiyohiro Nakayama*, Jan Ackermann*, Timur Levent Kesdogan* (first, equal) … Gordon Wetzstein (last; with Guibas, Guandao Yang, Korosteleva, Sorkine-Hornung). Stanford + ETH Zürich.
- Venue: CVPR 2025 (pp. 8138–8149). Project: georgenakayama.github.io/AIpparel
- One-line: fine-tune LLaVA-1.5-7B on GCD-MM (GarmentCodeData + text + images + edit pairs, >120K garments) with a compact drawing-command tokenizer (<SoP>/<L>/<B>/<tN>…) plus regression heads for continuous vertex/transform parameters, giving one model for text-, image-, text+image-to-pattern and language-driven editing.

## 1. Abstract — sentence by sentence
- S1 [context: why apparel matters] "Apparel is essential to human life, offering protection, mirroring cultural identities, and showcasing personal style."
- S2 [problem: cost] "Yet, the creation of garments remains a time-consuming process, largely due to the manual work involved in designing them."
- S3 [we introduce X, type] "To simplify this process, we introduce AIpparel, a multimodal foundation model for generating and editing sewing patterns."
- S4 [how: fine-tune LMMs on dataset, with scale] "Our model fine-tunes state-of-the-art large multimodal models (LMMs) on a custom-curated large-scale dataset of over 120,000 unique garments, each with multimodal annotations including text, images, and sewing patterns."
- S5 [technical contribution] "Additionally, we propose a novel tokenization scheme that concisely encodes these complex sewing patterns so that LLMs can learn to predict them efficiently."
- S6 [results: SOTA + new capability] "AIpparel achieves state-of-the-art performance in single-modal tasks, including text-to-garment and image-to-garment prediction, and enables novel multimodal garment generation applications such as interactive garment editing."
- S7 [link] "The project website is at …"

Logic chain: apparel essential → design is manual/slow → AIpparel = multimodal foundation model → trained by fine-tuning LMMs on 120K-garment multimodal dataset → tokenizer makes it tractable → SOTA single-modal + new multimodal editing.

Note: no explicit "prior work fails because" sentence in the abstract — the gap is implicit in "foundation model" + "multimodal."

## 2. Introduction — paragraph by paragraph
- P1 — "Clothing plays a crucial role in society, serving as a barrier against the elements, a reflection of societal norms, and a means of personal expression." Defines sewing patterns ("a set of flat 2D panels with standardized assembly instructions"); pattern making is hard due to "the complex geometric relationship between the 2D pattern and the draped 3D shape"; tailors iterate with verbal and visual feedback → motivation for multimodal generative models. [background + definition + importance]. Transition: "State-of-the-art sewing pattern prediction methods are…"
- P2 — "State-of-the-art sewing pattern prediction methods are designed to work with one specific input modality, such as 3D points, images, or language." Single-modal methods hard to adapt; two challenges: "First, no large-scale multimodal sewing pattern dataset is publicly available. Second, the capacity to accurately interpret multimodal inputs typically only emerges in large models with billions of parameters." [prior limit + two named challenges]. Transition: "In this paper, we propose to build such multimodal garment generative models by extending existing large multimodal models…"
- P3 — "In this paper, we propose to build such multimodal garment generative models by extending existing large multimodal models (LMMs) to understand sewing patterns with complex geometries." Answers challenge 1 (annotate GCD → 10× larger, >120K) and challenge 2 (tokenizer "both expressive … and concise enough to fit within the limited context length"). [our method, mapped to challenges]. Transition: "Combining these components, we present AIpparel…"
- P4 — "Combining these components, we present AIpparel, a large multimodal model for generating sewing patterns." Outperforms SOTA "often by a large margin"; unlocks new tasks. [results]. Transition: "Our contributions include:"

Contributions (verbatim):
- "We present GCD-MM, a multimodal sewing pattern dataset extending the largest public dataset of sewing patterns with multimodal annotations. We plan to publicly release the dataset…"
- "We develop a novel tokenization scheme and a new training objective for fine-tuning LMMs to predict sewing patterns. This tokenization method is critical for retargeting LMMs to multimodal garment prediction tasks efficiently."
- "We present AIpparel, the first multimodal foundation model for sewing pattern prediction capable of taking language, images, and sewing patterns as input."

Intro logic chain: clothing matters; patterns are the key artefact; 2D↔3D is hard; tailors use multimodal feedback → existing methods are single-modal → two challenges (data, scale) → extend LMMs: dataset + tokenizer → AIpparel: SOTA + new tasks → 3 contributions (data, method, model).

## 3. Related work
Run-in headings, three groups:
- "Garment Generation." Opens: "Prior works have studied learning-based garment generation represented in various formats, including images, 3D meshes, and sewing patterns." Positioning line early: "Our paper focuses on generating sewing patterns, which, compared to other representations, are industry standard and can be directly used for downstream simulation and manufacturing." Groups: retrieval, template parameters, scan cutting ("These algorithms usually require heuristics…"), deep learning ("task-specific models designed to only work well in a single modality"), Wang et al. multimodal but "limited to predicting simple garments with a predefined set of parameters." Closing: "In this paper, we aim to tackle the challenge of creating a large multimodal generative model by curating the first multimodal garment dataset with complex garment geometries and providing a scalable recipe building on existing large multimodal models."
- "Extending Large Multimodal Models." Opens: "Large multimodal models have gained significant attention for their ability to understand language and images." Two categories: optimization-free prompt engineering vs fine-tuning; LLaVA detail. Closing: "We build our work on top of LLaVA by fine-tuning it to understand sewing patterns. This presents unique challenges, however, due to the lack of pretrained encoders or learning-efficient representations for sewing patterns."
- "Garment Datasets." Opens: "Garment datasets mostly fall into one of the following three categories: 1) … 3D scans …, 2) … designer-created …, and 3) … procedurally generated sewing patterns." Closing with Table 1 comparison: "None of their annotations, however, contain all combinations of text, images, and sewing pattern edits, making them insufficient for training a multimodal sewing pattern generative model."

## 4. Method
- Overview (Sec. 3): "We propose a large multimodal generative model for sewing patterns by fine-tuning existing LMMs on a multimodal sewing pattern dataset. For this purpose, we first curate a sewing pattern dataset containing multimodal annotations (Sec. 3.1)." Then "We then describe how to train our model… (Sec. 3.2)." Fig. 2 referenced at the start of 3.2 ("Figure 2 shows an overview of our method.").
- Subsections: 3.1 Multimodal GarmentCode Dataset (Text Descriptions of Sewing Patterns; Language-instructed Sewing Pattern Editing) · 3.2 AIpparel (Pattern Representation; Sewing Pattern Tokenization; Notation; Continuous Parameters; Positional Embeddings; Training).
- Representation introduction: "Following GCD [30], we define sewing patterns as a set of 2D panels in 3D with stitching information. A sewing pattern P = (P, S) is a tuple consisting of N panels P = {P_1, …, P_N} and stitching information S." Then vertices/edges with wrap-around index k' = k mod n_i + 1, v_1 = 0, edge types (line/quadratic/cubic/arc), rigid transform R, panel name; stitches as a set of edge pairs.
- Formula motivated-then-stated: "Prior works use extensive zero-padding to make sure that all sewing patterns can be represented as a fixed-length vector [21, 28, 36]. This approach is impractical for the complex sewing patterns present in GCD-MM, as it leads to an extremely long context." → "Inspired by recent work on vector graphics generation [13], we develop a tokenization scheme to efficiently represent sewing patterns as a sequence of drawing commands." → E_g(P) = <SoG> E_p(P_1,S) ⋯ E_p(P_n,S) <EoG> (Eq. 1), with a worked token example. Loss Eq. 2 = CE + λ Σ ‖g_θ^(e)∘f_ϕ − v_2‖² + λ Σ ‖g_θ'^(R)∘f_ϕ − R‖².
- Design justification (quantified): "Compared to the DressCode tokenizer [21], our proposed scheme uses around 100 times fewer tokens to describe the same garment. On average, we represent a sewing pattern with around 250 tokens with a maximum of 838 tokens on GCD-MM, whereas DressCode uses more than 30k tokens." And for regression heads: "This introduces quantization error for the continuous parameters and uses more tokens per panel, leading to a longer, inefficient representation."

## 5. Evaluation design
- Metrics (exact): Panel L2, Rot L2, Transl L2 (cm except rotation); #Panel Accuracy ("percentage of sewing patterns with correctly predicted number of panels"); #Edge Accuracy ("percentage of correctly predicted edges in each correctly predicted panel"); #Stitch Accuracy; composite "Accuracy, a product of #Panel Accuracy and #Edge Accuracy."
- Baselines: SewFormer (pre-trained, SewFactory), SewFormer-FT (fine-tuned on GCD-MM), DressCode; for multimodal tasks SewFormer-FT† / DressCode† (inputs translated by GPT-4o / DALL-E, manually inspected); for editing SewFormer* / DressCode* (InstructPix2Pix + GPT-4o).
- Datasets: SewFactory (custom split), GCD-MM (90:5:5), DressCode's test set for the ablation (100 samples); multimodal benchmark of 100 garments = 5 input types × 20.
- No validity/simulation-success metric defined; "simulation-ready" is used qualitatively ("SewFormer does not produce simulation-ready sewing patterns despite fine-tuning," Fig. 3). Human study is in the supplementary only.
- Ablation (Tab. 5): tokenizer vs DressCode tokenizer, same backbone; "Ours w.o. reg." quantizes continuous params into 256 bins.

## 6. Numbers and claims worth citing
- Table 1 dataset sizes: Wang et al. 8k; Korosteleva & Lee 23.5k; SewFactory 19.1k; DressCode 20.3k; GCD 130k; GCD-MM 120k (text ✓ image ✓ edits ✓).
- Table 2 image-to-garment, SewFactory: SewFormer Panel L2 3.3 / #Panel 89.8 / #Edge 99.3 / Rot .008 / Transl 0.8 / #Stitch 99.2; AIpparel 2.8 / 93.9 / 99.9 / .005 / 0.6 / 99.8. GCD-MM: SewFormer-FT 12.3 / 79.4 / 44.7 / .040 / 4.5 / 2.8; AIpparel 5.4 / 85.2 / 82.7 / .020 / 2.7 / 77.2.
- Table 3 multimodal: SewFormer-FT† Acc 10.3 / Panel L2 22.4; DressCode† 0.6 / 31.0; AIpparel 59.0 / 6.1.
- Table 4 editing: SewFormer* 9.5 / 18.6; DressCode* 37.0 / 13.7; AIpparel 83.4 / 1.5.
- Table 5 ablation (text-to-garment, DressCode test, A6000): DressCode Acc 38.4 / L2 22.4 / 52.2 s; Ours w.o. reg. 79.0 / 7.2 / 3.4 s; Ours 85.0 / 6.1 / 2.1 s ("more than 25 times faster").
- Tokens: ~250 avg, 838 max vs >30k for DressCode's scheme on GCD-MM (Sec. 3.2).
- Limitation: "it is still constrained to garments representable by manifold surfaces. Design elements like pockets require non-manifold structures." And "Fabricating the generated garments is another interesting direction, which requires consideration of physical and material constraints during sewing pattern prediction."

## 7. Relevance to OUR idea
- Constraint enforcement: none. Stitches via learned tag tokens (<t1>…<tM>), geometry via regression heads; seam-length equality, symmetry, darts, ease are left to the model to learn statistically. #Stitch Acc on GCD-MM is 77.2% — i.e. ~23% of stitches wrong on complex patterns — a quantitative hook for our gap.
- Validity/sewability: only "simulation-ready" as a qualitative adjective. No validity metric. Editing: pattern + instruction → whole pattern re-emitted; evaluated by Accuracy/Panel L2 against a GT edited pattern (83.4% / 1.5 cm). Manufacturing/CAD: aspirational ("directly used for downstream simulation and manufacturing" in related work; "Fabricating … requires consideration of physical and material constraints" in limitations).
- Supports gap (quotes): "Fabricating the generated garments is another interesting direction, which requires consideration of physical and material constraints during sewing pattern prediction." Also the related-work framing of template methods: "These algorithms usually require heuristics, such as the output garment templates. This limits their flexibility to extend to different input modalities or more complex garment types." — we can argue harvested constraints are not templates.
- Threatens novelty: AIpparel already accepts sketches? No — image inputs are renders; but "The generated sewing patterns can be directly used to simulate the corresponding 3D garments" and the "foundation model" claim covers multimodal input broadly. Our differentiator: validity is a property of the output representation (constraint graph + solver), not of model accuracy; AIpparel's Table 2 shows accuracy collapses on complex data (Edge Acc 82.7, Stitch Acc 77.2), which is exactly where a solver guarantees hold.
- Useful counterpoint for our design: they argue against quantized tokens (quantization error, long context) in favour of regression heads — supports our VLM emitting rough geometry + symbolic constraints rather than exact coordinates.

## 8. Reusable sentence skeletons
1. "A key stage in [domain] is the development of [artifact]—[one-clause definition]. [Task] is a challenging task due to the complex [relationship] between [A] and [B]."
2. "State-of-the-art [task] methods are designed to work with one specific [dimension], such as [a], [b], or [c]. While effective within their respective domains, these [single-X] approaches are often challenging to adapt to [broader setting]."
3. "Expanding these methods to [goal] presents two primary challenges. First, [data gap]. Second, [capability gap]. It remains uncertain how to [scale/bridge]."
4. "[Doing X] requires representing [complex objects] in a format that [models] can understand—[format]. For this task, we develop a novel [method] that is both [expressive enough for Y] and [concise enough for Z]."
5. "Prior works use [approach] to make sure that [property]. This approach is impractical for [our harder setting], as it leads to [cost]. For example, [concrete number]."
6. "Compared to [baseline scheme], our proposed scheme uses around [N] times fewer [units] to describe the same [object]."
7. "Because no prior work handles [task], we adopt state-of-the-art [narrower] methods … and empower these baselines using [external tools] to translate [inputs] to their input domains."
8. "While the current representation enables [achievement], it is still constrained to [class]. [Feature] requires [structure not supported]. A promising direction is …"
