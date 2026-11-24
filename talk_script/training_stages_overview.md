# How Intelligence Gets Into a Language Model

*An overview of modern LLM training — and where Islamic scholarship can meaningfully intervene. Part 1 of the talk.*

The question running through this section is simple: **when a language model "knows" something or "behaves" a certain way, where did that come from?** Every stage of training is a different answer. Early stages lay down raw capability and world knowledge; later stages shape judgement, style, and values; and at inference time we can still shape behaviour without touching the weights at all.

The complementary question for this talk is: **at which of these stages can domain experts in Islamic scholarship intervene?** Not every stage is accessible — pretraining a frontier model from scratch is out of reach for almost anyone. But the pipeline opens up as it progresses, and by the back end of post-training, in-context learning, and agents, the door is wide open.

The unifying visual is GLM 4.5's pre- and mid-training pipeline:

![Pretraining and midtraining pipeline](../docs/images/pretraining_and_midtraining.png)

The output is a **base model**. The post-training pipeline then sculpts it into an assistant:

![Post-training pipeline](../docs/images/post-training.png)

---

## 1. Pretraining

Pretraining is where the raw substrate of intelligence is laid down. The model is fed enormous volumes of text — upwards of 30 trillion tokens for a model like GLM 4.5 — and learns language structure through **next-token prediction**, with cross-entropy loss over the vocabulary:

$$\mathcal{L}_{CE} = \frac{1}{T} \sum_{t=1}^{T} \log\ p_{\theta}(x_t \mid x_{<t})$$

Because we already have the text, *teacher forcing* lets us compute the loss at every token position in parallel.

Pretraining is itself a **multi-stage curriculum**:

- **Length curriculum.** Roughly 80% of the budget runs at short context (e.g. 4,096 tokens), learning facts, syntax, and world knowledge cheaply. The window is scaled up only in later stages, with positional encodings (typically RoPE) adjusted for long-range dependencies.
- **Data mixture curriculum.** A broad "cognitive foundation" is built first on general multilingual web text; the mixture is then shifted toward code, logic, and STEM once the foundation is secure.

**Qwen 3** makes this concrete: a *general stage* (30T+ tokens, 4k context, 119 languages), a *reasoning stage* (~5T high-quality tokens biased toward STEM/code), and a *long-context stage* (32k tokens, RoPE base scaled from 10,000 to 1,000,000, YaRN + Dual Chunk Attention applied at inference).

> **What gets injected:** language itself — grammar, vocabulary, broad world knowledge, the statistical shape of human writing. The model is a text-predictor, not yet an assistant.

### Islamic intervention at pretraining

Pretraining is the hardest stage to influence — compute costs are in the tens of millions of dollars. What *is* accessible, and what matters enormously, is **what goes into the data mixture.** The classical Islamic corpus is vast and unevenly represented in web-scale datasets; a model whose diet is 90% English web text will know far more about Christian systematic theology than Ashʿarī kalām.

Concrete contributions:
- **Open, cleanly-licensed corpora** of the six hadith collections (with isnads), major tafāsīr, usul al-fiqh, and madhab literature, properly tokenised and deduplicated.
- **High-quality classical Arabic** that preserves iʿrāb, sarf, and balāgha — the morphological richness most modern Arabic corpora flatten.
- **Advocacy** with frontier labs. Labs read public corpora; what is released is what gets trained on.

---

## 2. Midtraining

Pretraining ends with a model that is broadly literate but shallow in any specific domain, and whose context window is still short. **Midtraining is the bridge.** It is the stage that turns a general text-predictor into something domain-capable without paying the full cost of pretraining again.

Three concrete things midtraining accomplishes, which neither pretraining nor post-training does well:

**1. Capability injection through data density.** Pretraining is dominated by low-density web text — most tokens contribute little real signal. Midtraining swaps this out for **curated, high-density data** heavily weighted toward the capabilities the lab cares about: code, maths, scientific papers, structured reasoning traces. The loss is still next-token cross-entropy, but each gradient step moves the model further in a useful direction because the data is denser. This is why a few trillion tokens of midtraining can produce effects comparable to much larger pretraining runs.

**2. Context-length extension.** Trained from scratch on long sequences, a model fails to converge. Trained only on short sequences, it cannot generalise. The resolution is a **length curriculum** that lives in midtraining: 4k → 32k → 128k → 1M tokens, with positional-encoding adaptations like **YaRN (Yet another RoPE extensioN)** that rescale the RoPE frequency base so the model's short-context attention patterns transfer cleanly. Without this stage, long-context capability is impossible; with it, inference at 1M tokens becomes routine.

**3. The handoff to post-training.** Post-training is expensive per token and works best on a model that is already *capable* — SFT on a weak base model produces a weak assistant. Midtraining's job is to raise the capability ceiling so that post-training has something strong to shape.

Mechanically, midtraining is the same algorithm as pretraining — next-token prediction, teacher forcing, cross-entropy. What makes it a distinct stage is the **data policy and schedule**: dense, curated, domain-biased data, with a sharper learning-rate decay and the context-length curriculum run concurrently.

> **What gets injected:** sharper, use-case-aligned knowledge and the capacity to reason over long contexts. The model is now literate *and* capable in the domains the lab targeted.

### Islamic intervention at midtraining

Midtraining is where **density wins over volume**. Tens of billions of carefully curated tokens can measurably shift domain capability.

- **Reasoning corpora in Islamic form.** Just as midtraining uses code and maths to teach logical structure, it can use **worked usul al-fiqh deductions** — question, textual evidence, scholarly disagreement, resolution — as high-quality reasoning data. These are chains of inference every bit as structured as a mathematical proof.
- **Isnad-rich hadith data.** Chains of narration are explicit knowledge graphs; training on them teaches the model to track attribution.
- **Long-context classical texts.** Multi-volume works like *al-Mughnī* or *al-Majmūʿ* are exactly the kind of long, coherent, dense writing the long-context curriculum needs.

Midtraining is a credible target for well-resourced research consortia operating on open-weights bases.

---

## 3. Post-Training — SFT and RL

Post-training transitions a base model from "text predictor" to "controllable assistant". Modern frontier models are **hybrid reasoning engines** — able to answer trivially and to reason at length — and training both behaviours on one flat dataset makes them cannibalise. The industry answer is **isolated optimisation followed by fusion**: train each mode in its own environment, distil them into one checkpoint, then route between them.

Post-training has two complementary loops.

### 3a. Supervised Fine-Tuning (SFT)

SFT teaches the model to **answer in a specific format** rather than merely continue text. A **chat template** wraps turns in structured tokens; the loss is next-token cross-entropy as in pretraining, with two adjustments:
- **Smaller batch sizes** than pretraining.
- **Prompt masking** — user tokens are excluded from the loss so the model learns only to produce the assistant side.

For multi-turn data, we either compute loss only on the final assistant turn (masking all prior turns) or on every assistant turn (masking only user turns). Roughly a million high-quality prompt-completion pairs produces an excellent instruction-tuned model. **Quality dominates quantity.**

> **What gets injected:** the shape of helpful response. A few thousand careful examples from a domain expert can move the needle.

### 3b. Reinforcement Learning — PRM, GRPO, RLVR

SFT teaches the model what good answers look like; RL teaches it to **optimise for a signal**, pushing past what demonstrations can show. Three ideas define the modern RL stack.

**Process Reward Models (PRM).** A classical reward model scores only the final answer. A PRM scores **every reasoning step**, with a language modelling head that outputs a validity logit at step boundaries (typically a double newline or special token). Labels are per-step: $y_{s_i} \in \{0, 1\}$ for correct / incorrect. Training is per-step binary cross-entropy:

$$\mathcal{L}_{PRM}(\theta) = -\mathbb{E}_{(x,s) \sim \mathcal{D}} \left[\sum_{i=1}^{K} y_{s_i} \log r_\theta(s_i \mid x) + (1-y_{s_i}) \log (1 - r_\theta(s_i \mid x))\right]$$

PRMs are the mechanism by which the field moved from reward-at-the-end to reward-at-every-step — they solve the credit-assignment problem for long reasoning traces.

**Group Relative Policy Optimisation (GRPO).** The modern on-policy update. For each prompt we sample a *group* of $G$ completions, score each with a reward model (or verifier), and normalise within the group to get advantages:

$$\hat{A}_i = \frac{r_i - \mu_r}{\sigma_r + \epsilon}$$

A rollout better than the group average gets a positive advantage, worse gets negative. The GRPO objective adds PPO-style clipping and a KL penalty to a frozen reference policy:

$$\mathcal{L}_{GRPO}(\theta) = \frac{1}{G} \sum_{i=1}^{G} \frac{1}{|o_i|} \sum_{t=1}^{|o_i|} -\Bigl[\min\bigl(\rho_t(\theta)\hat{A}_i,\ \text{clip}(\rho_t(\theta), 1-\epsilon, 1+\epsilon)\hat{A}_i\bigr) - \beta\, \mathbb{D}_{KL}(\pi_\theta \| \pi_{\theta_{ref}})\Bigr]$$

where $\rho_t(\theta) = \pi_\theta(o_{i,t} \mid q, o_{i,<t}) / \pi_{\theta_{\text{old}}}(o_{i,t} \mid q, o_{i,<t})$ is the per-token importance ratio. The clip prevents the update from drifting too far from the sampling policy; the KL term anchors the trainable policy to a frozen reference so it does not drift from its SFT base.

In practice GRPO runs three model copies concurrently — a frozen reference, the trainable policy, and a serving copy producing rollouts:

![Three model copies used in GRPO](../docs/images/model_copies.png)

And the per-step loop:

![GRPO step-by-step](../docs/images/grpo_models_step.jpeg)

**RL with Verifiable Rewards (RLVR).** When correctness is objectively checkable — a maths answer, a passing unit test, an exact-match citation — a **deterministic verifier** replaces the learned reward model. The model generates thousands of candidates; the verifier scores them for free, with no human bottleneck and no reward hacking. RLVR is the technique behind the recent generation of strong reasoning models: the compute goes into exploration, and the signal is clean.

RLVR extends to anything we can mechanically check. For open-ended behaviour it fails — correctness is not defined. For those cases we fall back to learned reward models or, increasingly, to rubric-based rewards (§4).

> **What gets injected:** judgement. RL is how a model learns to *prefer* one answer over another, how it learns to reason through a problem rather than guess, and how it learns to follow objective rules.

### Islamic intervention at post-training

This is where domain experts have the **most leverage per hour of effort**.

- **Islamic SFT corpora.** A few thousand scholar-written or scholar-reviewed Q&A pairs — aqeedah, fiqh across the four Sunni madhāhib, sīra, tafsīr — with completions that model the *behaviour* you want: proper citation, honest expression of scholarly disagreement, refusal to issue fatwas inappropriately.
- **Islamic RLVR.** Many things are objectively checkable. Quran citations can be verified against the ʿUthmānic muṣḥaf; hadith attributions against the canonical collections; classical quotations against referenced editions. A **deterministic citation verifier is an Islamic RLVR environment** — potentially the single most useful engineering artefact for training reliable scholarly citation.
- **Process rewards for fiqh.** A PRM for fiqh reasoning scores each step of a legal deduction — identifying the ruling, the relevant evidence, the scholarly positions, the preferred view with reasoning — independently. Directly analogous to the mathematical PRMs driving recent frontier reasoning.
- **Benchmark construction.** A rigorous, scholar-validated benchmark — call it *IslamicEval* — is itself a contribution independent of any model. The field has no equivalent to MMLU or GSM8K for Islamic knowledge.

---

## 4. Character Training

The stages above decide what the model *can* do. Character training decides who it *is*. It is a sub-phase of post-training focused on crafting stable traits — personality, values, manner of response — into the weights. Fine-tuning for character is empirically **more robust than prompting**: a persona baked into the weights is harder to jailbreak away than one asserted in a system prompt.

The field has converged on three main techniques: **Constitutional AI**, **rubric-based rewards**, and **persona vectors / activation interventions**.

### 4.1 Constitutional AI (CAI)

Anthropic's Constitutional AI is the earliest large-scale use of **synthetic data** for RLHF. The input is a **constitution** $\mathcal{C} = \{c_0, c_1, \dots, c_n\}$ — a human-written set of principles ("be truthful", "avoid violence", "respect the dignity of persons"). The output is a trained model whose behaviour reflects those principles. No new human preference data is collected; the data is **generated by a model**, critiqued against the constitution, and used for RLHF as normal (hence "RLAIF", RL from AI feedback).

![Constitutional AI — synthetic data from a written constitution](../docs/CAI.png)

Mechanically there are two data-generation routes:

**1. Constitutional critique data (for SFT).** Starting from a prompt $x$ and an initial completion $y^0$, repeatedly sample a principle $c_i \in \mathcal{C}$ and ask the model to revise its latest output to better align with $c_i$:

$$y^0 \xrightarrow{c_{i_1}} y^1 \xrightarrow{c_{i_2}} y^2 \xrightarrow{\cdots} y^n$$

The final training point is the prompt $x$ paired with the final completion $y^n$. The model is then SFT'd on these $(x, y^n)$ pairs. The constitution's principles are now distilled into the weights via next-token prediction on constitution-aligned completions.

**2. Constitutional preference data (for RL).** Given a prompt $x$, two existing completions $y_A$ and $y_B$ from a prior RLHF dataset, and a subset of principles $\{c_0, \dots, c_n\} \subset \mathcal{C}$, ask a *feedback model* to select which completion is better aligned with the principle. This produces synthetic preference pairs that train a reward model, which then drives GRPO (or PPO) exactly as a human-labelled preference dataset would.

The crucial property is that **the constitution is a short human-written document**, not a million labels. Scaling comes from the LLM that generates and critiques data from it.

### 4.2 Rubric-based Rewards

Rubrics are the natural evolution of CAI into the RLVR era. RLVR works beautifully when there is a verifier; rubrics are a way to build **nearly-verifiable criteria** for prompts that lack a crisp right answer — scientific writing, explanation, open-ended analysis.

A rubric is a structured checklist of criteria for a specific prompt, with weights indicating importance. A grader model scores a candidate completion against each rubric item; the weighted sum becomes the reward signal for RL.

![Example rubric with Hard Rules and Principles](../docs/rubric.png)

Typical structure per rubric item:
- **Title** (2–4 words)
- **Description** (one sentence, prefixed with a category tag, explicitly stating what to look for)
- **Category** — *Essential* (critical facts / safety checks; failure invalidates the response), *Important* (key reasoning or completeness; strongly affects quality), *Optional* (nice-to-have style or depth), *Pitfall* (common mistakes or omissions to flag).
- **Weight** on an integer scale (e.g. 1–5, with 5 most important)

A supervising LLM generates 7–20 items per prompt, outputting the rubric as a JSON object. The grader is then an LLM judge that applies the rubric to a candidate response and returns a weighted score. With this, we get **principle-grounded, prompt-specific rewards** that behave like verifiers — enough to drive stable RL on open-ended tasks. Empirically, RL-with-rubrics now produces measurable improvements on scientific reasoning and factuality that pure preference-based RL struggled to achieve.

The relationship to CAI is direct: CAI applies a general constitution across all prompts; rubrics specialise the critique to a specific prompt. Rubrics are the fine-grained realisation of the same core idea — *written principles, LLM-applied, used as training signal*.

### 4.3 Persona Vectors and Activation Interventions

Alongside weight-level character training, there is a growing toolkit of **inference-time** interventions that reshape behaviour by directly editing the model's internal activations — no training required.

**Persona Vectors.** For a target trait (e.g. sycophancy, evil, humility), generate paired responses: one set under a system prompt eliciting the trait, one suppressing it. Extract mean residual-stream activations at a chosen layer $l$ for each set, and take the difference of means:

$$V_l = \frac{1}{|S^+|} \sum_{i \in S^+} a_l^{(i)} - \frac{1}{|S^-|} \sum_{j \in S^-} a_l^{(j)}$$

This static vector points in the "trait-positive" direction. At inference, intervene on every token's residual stream:

$$h_l \leftarrow h_l + \alpha V_l$$

Positive $\alpha$ amplifies the trait; negative $\alpha$ suppresses it. The persona-vector finding — that abstract traits correspond to roughly linear directions in the residual stream — is one of the most actionable interpretability results of the last two years.

**The Assistant Axis.** Extract persona vectors for hundreds of role archetypes and run PCA. The first principal component turns out to be the "default helpful assistant" direction. In long, sensitive conversations a model can drift away from that direction; **activation capping** projects the current activation onto the Assistant axis and pulls it back when it falls below a threshold:

$$h' = h - v \cdot \min(\langle h, v \rangle - \tau, 0)$$

A mechanical defence against conversational drift.

> **What gets injected:** *character*. This is the most explicit opportunity for value-alignment work, and the stage with the clearest home for the Islamic concept of adab.

### Islamic intervention at character training

- **An Islamic constitution.** A scholar-authored constitution — a hundred lines — of principles the model must respect: *do not issue binding fatwas to anonymous questioners; always distinguish ijmāʿ from mukhtalaf fīhi; attribute rulings to specific scholars and madhāhib; respect the dignity of the Ṣaḥāba, the Ahl al-Bayt, and the scholars; acknowledge the limits of one's knowledge; prefer the language of the classical tradition when both it and a modern equivalent are available*. This single document is the input to both CAI critique-data generation *and* CAI preference-data generation. It is the highest-leverage artefact in this entire pipeline.
- **Islamic rubrics.** Per-prompt rubrics for common Islamic question types, with Essential items for correct citation and non-fabrication of hadith, Important items for scholarly attribution and acknowledgement of disagreement, and Pitfall items for the specific failure modes of LLMs on religious content (confident madhab-mixing, inventing isnads, declaring issues settled that aren't). RL against these rubrics is direct training for Islamic adab.
- **Persona vectors for Islamic traits.** An empirical research question — can `tawāduʿ`, `taqwā`, or `waraʿ` be isolated as linear directions in the residual stream? — that is unusually tractable for a joint scholar–ML team.
- **An Islamic scholar axis.** Define it by contrasting scholarly responses against general-purpose assistant responses. Activation capping against this axis is a technical implementation of *istiqāma* — steadfastness against conversational drift away from scholarly comportment.

---

## 5. Inference-Time Methods — ICL, RAG, and Agents

Everything above injects intelligence by changing weights. The next techniques leave the weights frozen and inject knowledge *through the prompt* at inference time. They are the most accessible interventions on the entire pipeline.

**In-Context Learning (ICL).** Given a trained LLM, a few examples placed in the prompt — zero-shot, few-shot, or chain-of-thought — are enough to elicit new task behaviour, with no weight updates. The capability is *emergent* at scale; mechanistically, the model is pattern-matching inside its attention. Nothing is actually learned: the "knowledge" lives in the context window and vanishes when the conversation ends. Sensitive to wording, bounded by context length, unreliable — but free.

**Retrieval-Augmented Generation (RAG)** is ICL with its context automatically assembled from an external store. The pipeline: (1) chunk a corpus, (2) embed each chunk, (3) index into a vector DB (FAISS, Qdrant, pgvector), (4) at query time embed the user's question, retrieve top-$k$, optionally rerank, and inject the retrieved chunks into the prompt alongside the question. The model then generates grounded in those passages.

RAG lets you inject private, domain-specific, or up-to-date knowledge **without retraining**. The main failure modes: poor chunking (too small loses context, too large hurts retrieval), weak embeddings (general-purpose embedders handle classical Arabic badly), *lost-in-the-middle* attention falloff, and the model ignoring or misquoting the retrieved context. Evaluation has to check *both* retrieval and generation faithfulness.

**Agents.** An agent is an LLM in a *loop*, equipped with tools, taking multi-step actions toward a goal — reason, act, observe, repeat. The core patterns are **ReAct** (interleaved reasoning and tool calls), structured **tool use / function calling**, **planning** with subtask decomposition, **reflection/critique** loops, and **multi-agent systems** with specialised roles. Memory is the context window short-term and a vector store long-term (RAG that the agent controls).

The challenges are structural:
- **Compounding errors.** 95% reliable per step → under 60% end-to-end at ten steps.
- **Context drift** over long trajectories.
- **Cost** (dozens of LLM calls per task) and **tool reliability**.
- **Evaluation is trajectory-level**, not output-level. Approaches like **RULER** score multiple full trajectories against each other via a plain-language rubric and feed those scores into GRPO as rewards. This is how modern agents are trained: RL on sequences of actions, not single responses.

Agents are where training-time intelligence (SFT, RL, character) and inference-time intelligence (ICL, RAG, loops) converge — and where the stakes of misalignment become concrete, because the model doesn't just *say* the wrong thing, it *does* the wrong thing.

### Islamic intervention at inference time

- **Curated, verified RAG corpora** with explicit metadata: the Quran with canonical translations and major tafāsīr; the six canonical hadith collections with grading (ṣaḥīḥ / ḥasan / ḍaʿīf); fiqh works tagged by madhab; biographical (rijāl) literature; fatwa archives segregated by issuing body. Structure-aware chunking: hadith at hadith boundaries, verses at āya boundaries, legal opinions carrying their citation chain forward.
- **Domain-specialised embeddings** for classical Arabic, trained with contrastive pairs drawn from scholar-validated semantic equivalences.
- **Verified reference tools for agents** — hadith lookup returning the full chain and grading, Quran lookup indexed by sūra/āya/qirāʾāt, tafsir browser, rijāl lookup, fatwa archive search. Each tool is a small engineering project; collectively they form the environment an Islamic agent operates in.
- **Multi-agent fiqh workflows.** A *researcher* agent gathers evidence; a *madhab-specialist* interprets it from each school's perspective; a *critic* checks citations and flags unsupported claims; a *synthesiser* produces the final response. This mirrors a classical fiqh council in structure.
- **Hard authorisation guardrails.** No agent should emit text that reads like a binding fatwa. Guardrails live in the tool allowlist and the output schema, not only in the prompt.

---

## 6. Getting Involved

The pipeline makes one thing clear: **meaningful contribution to Islamic AI does not require a GPU cluster.** It requires domain expertise, discipline, and willingness to publish in a form the ML community can use.

**For scholars and students of the Islamic sciences (no coding required):**
- Draft the constitution — a short, principled document of what an Islamically well-formed assistant should and should not do. Raw material for CAI and rubrics.
- Author preference pairs — two candidate responses per question, which is better, and why.
- Write rubrics for common Islamic question types.
- Curate reference corpora — canonical editions, OCR cleanup, isnad and citation verification.

**For developers (laptop-scale):**
- Build an Islamic RAG system over a verified corpus. Evaluate rigorously (retrieval precision/recall, faithfulness, hallucination rate) and open-source it.
- Fine-tune an open-weights base (Qwen, Llama, Mistral) with SFT on scholar-reviewed Q&A.
- Train and release a classical-Arabic / Islamic-text embedding model.
- Implement a hadith/Quran citation verifier — the atomic unit of Islamic RLVR.

**For labs and well-resourced research groups:**
- Build **IslamicEval** — a scholar-validated benchmark covering aqeedah, fiqh across madhāhib, hadith, sīra, tafsīr, with difficulty tiers and madhab-aware grading. The single most impactful artefact the community could produce.
- Train a reward model on Islamic preference data and release it.
- Replicate persona-vector extraction for Islamic traits (tawāduʿ, adab, waraʿ) and report whether they are linearly separable.
- See Appendix A for a concrete bounded research direction (Quranic manuscripts).

**For everyone:**
- Release openly — HuggingFace datasets, open code, preprints. A privately-held Islamic benchmark cannot influence the frontier.
- Document methodology rigorously. Who collected the data? Who validated it? What are the blind spots?
- Build scholar–engineer teams. The bottleneck is not ML talent and it is not scholarly talent — it is teams that contain both.

---

## The Through-Line

| Stage | Where intelligence lives | Islamic intervention point |
|---|---|---|
| Pretraining | Weights (foundation) | Open corpora of classical texts |
| Midtraining | Weights (targeted capability + long context) | Reasoning corpora in usul form, isnad graphs |
| SFT | Weights (response shape) | Scholar-written Q&A pairs |
| RL (PRM / GRPO / RLVR) | Weights (judgement) | Citation verifiers, fiqh PRMs |
| Character training | Weights (values, persona) | Islamic constitution, rubrics, adab axis |
| ICL / RAG / Agents | Prompt + trained tool use | Curated corpora, verified tools, fiqh workflows |

The further down this list, the lower the cost of iteration — and the more directly a non-ML specialist can influence what the model does.

The classical Islamic sciences have preserved, for over fourteen centuries, the kind of structured, high-quality, deliberately-transmitted knowledge that modern ML most struggles to acquire. The work of this generation is to bring the two traditions into honest, careful conversation.

Part 2 of this talk picks up exactly here.

---

## Appendix A — Analogy: Quranic Manuscripts and Reconstruction

LLMs and vision-language models have quietly become extraordinary tools for **language and text reconstruction**. Ithaca reconstructs damaged Greek inscriptions; similar models have helped date and restore cuneiform tablets, Dead Sea Scroll fragments, and medieval Latin palimpsests. The underlying capability is the same one that powers ICL: given a lot of context and a gap, predict what fills the gap — now in the domain of ancient scripts, with uncertainty quantification.

The same capability has a careful, respectful application in Quranic **manuscript studies** — with hard boundaries written in from the start.

**The essential framing.** The Quran itself has been preserved by **tawātur** since the time of the Prophet ﷺ and the ʿUthmānic codification. The text is not in doubt and is not under reconstruction. What *is* a rich scholarly field is the **material corpus of early manuscripts** — Hijāzī and early Kūfic codices, the Ṣanʿāʾ palimpsest, the Birmingham folios, the Topkapı and Samarkand copies — studied for their paleography, rasm variations, orthographic conventions, and their relationship to the canonical qirāʾāt recorded in the classical tradition.

**Where modern VLMs can serve the tradition:**
- **Paleographic assistance.** A model trained on labelled images of early Arabic scripts proposes candidate readings for damaged or faded portions, with confidence scores, for a human scholar to verify. The output is a hypothesis, not a reading.
- **Rasm and dotting analysis.** Early manuscripts often lack nuqaṭ and ḥarakāt. A model that has learned classical-Arabic statistics can suggest, for a given ambiguous rasm, which qirāʾāt readings are consistent with it — cross-referenced against al-Dānī's *al-Taysīr* and Ibn al-Jazarī's *al-Nashr*.
- **Fragment matching.** Embedding-based retrieval matches a loose folio against known manuscript corpora to suggest its origin.
- **Dating by style.** Classifiers used for Latin paleography can be trained on Arabic scripts to estimate century and region.
- **Qirāʾāt alignment.** The most interesting case. Quranic scholarship already has the complete record of the authorised readings — the ten qirāʾāt with their chains back to the Prophet ﷺ. A model that has learned both manuscript statistics *and* the qirāʾāt literature acts as a bridge: for any manuscript variation point, it retrieves the matching qirāʾa, its chain, and its authorising imām. The task is **alignment and retrieval**, not reconstruction.

**Hard boundaries, written into the system:**
- The model *never* claims to reconstruct the Quran. Manuscripts are historical witnesses *to* a preserved text, not the source of it.
- Every proposed reading is a candidate against the canonical qirāʾāt, surfaced for scholar verification.
- Manuscript paleography (a historical science) is distinguished explicitly from Quranic text (a preserved reality).
- Oversight by qualified qurrāʾ and manuscript specialists is a hard requirement, not a check-box.

Within those boundaries this is exactly the kind of project that showcases what AI can do *in service of* a tradition rather than in replacement of it.
