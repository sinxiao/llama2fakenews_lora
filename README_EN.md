# llama2fakenews_lora

[中文](README.md) | **English**

[![License: MIT](https://img.shields.io/badge/License-MIT-2E7D6B.svg?style=flat-square)](LICENSE) ![Python](https://img.shields.io/badge/Python-3.10-21567B.svg?style=flat-square) ![PyTorch](https://img.shields.io/badge/PyTorch-2.x-21567B.svg?style=flat-square) ![Model](https://img.shields.io/badge/Model-LLaMA2--7B-16202B.svg?style=flat-square) ![PEFT](https://img.shields.io/badge/PEFT-LoRA%20r%3D16%20%C2%B7%200.10%25-8C5A3B.svg?style=flat-square) ![Datasets](https://img.shields.io/badge/Datasets-3-6B7785.svg?style=flat-square)

A reproduction project for binary English fake-news detection (real / fake) using **LLaMA2-7B + LoRA**, together with the code and data behind the UUM master's research report *AN IMPROVED LARGE LANGUAGE MODEL FOR FAKE NEWS RECOGNITION SYSTEM*.

- Model: `togethercomputer/Llama-2-7B-32K-Instruct` wrapped with `LlamaForSequenceClassification` (num_labels=2) + PEFT/LoRA
- Training: AdamW (lr=1e-5), CrossEntropyLoss, batch_size=2, 12 epochs, accuracy measured on a held-out split each epoch
- Results: **96.66%** on FakeNews Challenge long articles, **95.33%** on COVID-19 tweets, **63.98%** on the LIAR political-statement set

---

## 1. Background and Objectives

Fake news detection is a major NLP problem but faces three practical obstacles: high-quality labeled data is scarce; privacy and ethical constraints limit data availability; and the real/fake class balance is skewed. Traditional approaches also struggle to model "the broader narrative" and "the specific circumstances" at the same time.

This work performs sequence classification with an LLM (LLaMA2-7B) and fine-tunes it under LoRA so that a limited GPU budget suffices. Three objectives:

1. Build/integrate a benchmark dataset collection for fake news detection (long articles + short statements + social-media tweets);
2. Implement a fake news detection system via LLM fine-tuning;
3. Evaluate its performance and compare it with existing methods (SVM, KnowBert-W+W, Naive Bayes, Decision Tree, etc.).

**Key conclusion**: LoRA-tuned LLaMA2 outperforms existing methods on high-quality, in-domain data (96.66% on long articles, 95.33% on COVID-19 tweets, versus SVM 93.46% on COVID-19 and KnowBert-W+W 28.95% on LIAR), but does poorly on LIAR-style short, colloquial, noisily labeled political statements (63.98%). The effect of LLM-based fake news detection therefore depends heavily on data type and annotation quality, while both training and deployment remain constrained by GPU/CPU/memory and concurrency limits.

---

## 2. Technical Highlights and Significance (what is **actually implemented in this codebase**)

### 2.1 At a Glance

| # | Highlight | Where it lives | Significance |
| --- | --- | --- | --- |
| 1 | **LoRA adapts a 7B model while training only 0.10% of its parameters** | cell 4 `LoraConfig` + `get_peft_model` | Moves 7B fine-tuning from "multi-GPU" down to **a single A100 40GB**, cutting cost by ~3 orders of magnitude |
| 2 | **Sequence-classification head instead of generative prompting** | cell 3 `LlamaForSequenceClassification(num_labels=2)` | One forward pass yields logits, **faster and more stable** than "ask the model to write real/fake", and directly supports cross-entropy |
| 3 | **Index-based lazy loading**: Dataset yields only indices, slicing + tokenization happen in the loop | cell 10 / 12 `CustomDataset` | Full-corpus tokenization never sits in VRAM, so **long text fits even at batch_size=2** |
| 4 | **Two-stage long-text compression**: summarization pipeline + word-count fallback | cell 20 `summarize_text` | Breaks the **~400-word OOM ceiling** stated in the paper; long articles enter LLM classification for the first time |
| 5 | **Three heterogeneous datasets unified into one binary schema** | cell 7 / 15 / 19 | One model and one hyper-parameter set evaluated across three data types, delivering the "build a benchmark" objective |
| 6 | **Per-epoch loss/accuracy persisted and plotted** | cell 12–13 `score_nums` / `showimage` | Directly produces Figures 4.1–4.3 and the per-round table, making **experiments traceable** |

### 2.2 In Detail

**① LoRA low-rank adaptation: making 7B fine-tuning affordable**

Low-rank branches are injected only into the attention projections `q_proj` / `v_proj` (`r=16, alpha=16, dropout=0.1`) while the backbone stays frozen; `modules_to_save=["classifier"]` keeps the freshly initialized classification head alongside the adapter. Based on the LLaMA2-7B architecture, trainable parameters are about **6.82M**, i.e. **0.10% of the 6.74B total**.

> **Significance**: the paper's own constraint is "computational resource limitations". LoRA turns that hard gate into a soft one — **no backbone retraining, original weights untouched, a few tens of MB of adapter output** — so a small lab or an individual researcher can reproduce a 7B-scale experiment in a vertical domain. This is the paper's main **engineering contribution** (LoRA itself is prior art; here it is an effective composition and validation, not a new algorithm).

**② Discriminative classification head instead of prompting**

`LlamaForSequenceClassification` from `transformers` is wired straight to `CrossEntropyLoss`; the 2-dim logits are reduced with `argmax`. The paper also documents two selection decisions: ChatGLM2 was excluded because transformers **ships no matching classification class**, and the ChatGPT API was rejected because it **incurs extra cost**.

> **Significance**: reframing detection as standard supervised classification makes **metrics computable, results comparable and inference controllable**, while keeping the same training skeleton for a later swap to 13B/70B.

**③ Index-based lazy loading: a VRAM-friendly data pipeline**

`CustomDataset.__getitem__` returns only `np.array([idx])`; the actual text slicing, `tokenizer(..., truncation=True, padding=True)` and `.to(device)` all happen inside the training loop.

> **Significance**: this is **the precondition for running at batch_size=2** — pre-tokenizing all ~10k samples would exhaust VRAM before training even starts. The pattern decouples VRAM usage from dataset size and ties it to batch size instead, a key engineering trick under tight resources.

**④ Long-text compression: turning "cannot fit" into "can fit"**

Samples longer than 200 words go through `pipeline("summarization")` (`max_length=200, min_length=60, length_penalty=2.0, max_time=120`); if summarization throws, it **falls back to the first 199 words**, and anything under 200 words passes through unchanged.

> **Significance**: the paper states outright that texts beyond roughly 400 words cause GPU OOM. The summarizer is therefore not cosmetic preprocessing but **a necessary condition for long-text tasks on a 40GB card**; the two-level fallback keeps a single bad record from aborting an epoch. The cost is information loss (mitigable with sliding-window segmentation plus paragraph-level aggregation).

**⑤ Unified schema across heterogeneous datasets: from "three datasets" to "one benchmark"**

| Source | Original labels | Folding rule |
| --- | --- | --- |
| LIAR | 6 levels (false / half-true / mostly-true / true / barely-true / pants-fire) | `0/4/5 → 0`, `1/2/3 → 1` |
| COVID-19 tweets | `real` / `fake` | `real → 1`, `fake → 0` |
| FakeNews Challenge | articles of widely varying length | true `1` / fake `0`, 1000 sampled each |

Once everything is reduced to `text` + `Type`, **the same model, hyper-parameters and evaluation function** can be compared across all three.

> **Significance**: this is objective ① ("synthesize a benchmark dataset usable for fake news detection") in concrete form. It also surfaces the paper's most valuable finding — **the same model scores 96.66% / 95.33% / 63.98%, a 33-percentage-point spread** — showing that "fake news detection" is not one capability but a family that varies sharply with text length, contextual completeness and annotation subjectivity.

**⑥ Fully traceable training**

`loss_nums` / `score_nums` are recorded per epoch, `showimage` writes `Loss.png` / `Accuracy.png`, and cell 13 prints max / min / mean / std.

> **Significance**: the paper's per-round table and three curves (Figures 4.1–4.3) come directly from here. **Results are reported as full trajectories, not single points** — which is exactly why the overfitting signature ("plateau from epoch 3, loss drifting up afterwards") becomes visible (see 7.2).

### 2.3 Academic Significance: a Positive Result with Boundaries

- **Positive**: on data with **complete context and relatively objective labels** — long articles and pandemic tweets — LoRA-LLaMA2 reaches 96.66% and 95.33%, **above SVM (93.46%) and KnowBert-W+W (28.95%)**, validating "parameter-efficient tuning + large-model semantic priors" for vertical-domain fake news detection.
- **Boundaries (also reported honestly by the paper)**: LIAR reaches only 63.98% because single-sentence political claims lack verifiable context; on the long-article set **Decision Tree at 99.55% beats LLaMA2**, showing that lexical features already suffice there and the LLM gain is not unconditional.
- **Transferable value**: the conclusion rests on a testable claim — **data quality and task shape cap the achievable LLM gain** — which is more useful than a single inflated number. The accompanying LoRA configuration, compression strategy and index-based data pipeline form a **reusable low-cost baseline on a single GPU**.

---

## 3. Why This Project Is Worth a Look

**In one line**: one A100, one notebook and three ready-made datasets are enough to reach a 96.66% fake news detection baseline — and to know exactly which data it breaks on.

| Strength | What it is | What it gives you |
| --- | --- | --- |
| **Runs on a single GPU** | LoRA trains only 0.10% of parameters; 7B fine-tuning fits a Colab A100 40GB | Do 7B experiments without a multi-GPU cluster, at low trial-and-error cost |
| **Data ready out of the box** | LIAR / COVID-19 tweets / FakeNews Challenge are already label-folded, unified into `text` + `Type`, and committed | Skips the data hunting and label-alignment work up front |
| **Scores you can cite** | 96.66% / 95.33% / 63.98% on three datasets plus a 5-model comparison table (SVM, KnowBert-W+W, Naive Bayes, Decision Tree) | Drop straight into a paper or deck comparison table, no baseline hunting |
| **Code as documentation** | 25 cells laid out linearly: setup → load model → clean → train → plot → save; switching datasets means changing 2 variables | Reproduce by running cells in order, no need to read the whole repo |
| **A complete paper kit** | Bilingual README + 39-page defense deck + full research report + MIT license | Reusable as a skeleton for a thesis or course project |
| **Portable to your own domain** | Prepare `text` + `Type` only (medical rumors, financial claims, review spam, public opinion) and edit the data cell | Near-zero code change to switch domains |
| **Even the "failures" are useful** | Reports honestly that LIAR reaches only 63.98% and that Decision Tree beats the LLM on long articles | A genuine negative result for the discussion chapter, not a one-sided story |

**Who it is for**: students starting with LLM fine-tuning (a complete minimal loop), paper authors who need a reproducible baseline (comparison numbers and per-epoch traces), and engineers prototyping rumor or fake news detection (settled data schema and inference pipeline).

---

## 4. Repository Layout

| File | Description |
| --- | --- |
| `llmfakenews.ipynb` | Main experiment notebook: environment setup → model loading → LoRA config → cleaning/data construction → training and evaluation → weight export |
| `Fake News Detection using LLaMA222.pdf` | Defense slide deck (39 pages) with the experimental environment, per-epoch results, cross-dataset summary and discussion |
| `Final_report_xuhuajie_for_resherch.docx` | Full research report (abstract / literature review / methodology / references) |
| `liar_train.csv` / `liar_validation.csv` / `liar_test.csv` | LIAR dataset, already folded to binary labels |
| `tweet_Constraint_Train.csv` | COVID-19 fake news tweets (Constraint@AAAI2021) with the original `real`/`fake` labels |
| `long_fake_news_after_summerize.csv` | FakeNews Challenge long articles **after summarization** — the finished training set (2000 rows, 1:1 balanced) |
| `README.md` / `README_EN.md` | Chinese / English documentation |
| `docs/*.png` | README figures and covers: training curves, peak-accuracy comparison, three social-preview variants (dark / light / academic); regenerate with the matching `docs/*.py` |
| `LICENSE` | MIT License |
| `.gitignore` | Excludes IDE files, caches, model weights and training artifacts |

> Note: `./long_True.csv` and `./long_Fake.csv` (the raw long-article files read by the notebook) are **not included**; only the summarized `long_fake_news_after_summerize.csv` is committed. Rerunning the summarization step requires those two files.

---

## 5. Datasets and Label Conventions

| Dataset | File | Size | Original labels | Schema used here |
| --- | --- | --- | --- | --- |
| LIAR (ActiveLoop AI version, HF `load_dataset("liar")`) | `liar_*.csv` | train 10,269 / val 1,284 / test 1,283 | 0=false, 1=half-true, 2=mostly-true, 3=true, 4=barely-true, 5=pants-fire | `0/4/5 → 0` (fake), `1/2/3 → 1` (real); train has 5,772 positives and 4,497 negatives |
| COVID-19 Fake News (Constraint@AAAI2021) | `tweet_Constraint_Train.csv` | 6,420 | `real` / `fake` | `real → 1`, `fake → 0`; measured 3,360 real / 3,060 fake |
| FakeNews Challenge articles | `long_fake_news_after_summerize.csv` | 2,000 | long text (most >200 words, some >800) | true `1` / fake `0`, 1,000 each, sampled with `random_state=999` |

All three end up as `text` + `Type` (0/1). The three LIAR CSVs were generated by cell 7 downloading from HuggingFace and rewriting the files, so their first column is a redundant row-index column.

---

## 6. Method Details

### 6.1 Text Cleaning (four cascaded rules)

Applied in order to the `text` column:

1. `basic_cleaning`: strip `http://www.xxx.com`-style links, drop every non-letter and non-space character, replace masked profanity (`****`) with `swear`;
2. `remove_emoji`: remove emoji by Unicode ranges (1F600–1F64F, 1F300–1F5FF, 1F680–1F6FF, 1F1E0–1F1FF, 2702–27B0, 24C2–1F251);
3. `remove_html`: strip `<.*?>` tags;
4. `remove_multiplechars`: `(.)\1{3,}` → `\1`, collapsing runs of 4+ repeated characters.

### 6.2 Long-Text Summarization (key engineering point)

LLaMA2 overflows VRAM on Colab A100 40GB beyond roughly 400 words, so samples over 200 words are compressed with `transformers.pipeline("summarization")`:

- Parameters: `max_length=200, min_length=60, length_penalty=2.0, max_time=120`
- Fallback: on exception, keep the first 199 words; text under 200 words passes through unchanged

### 6.3 LoRA Configuration

```python
LoraConfig(
    r=16,
    lora_alpha=16,
    target_modules=["q_proj", "v_proj"],   # inject into attention Q/V projections only
    lora_dropout=0.1,
    bias="none",
    modules_to_save=["classifier"],        # save the classification head with the adapter
)
```

Loading the classifier: `torch_dtype=torch.float16`, `device_map='cuda:0'`, `num_labels=2`; tokenizer with `use_fast=False`, `trust_remote_code=True`, `padding_side="left"`, `pad_token="<|endoftext|>"`, followed by `resize_token_embeddings`.

### 6.4 Training and Evaluation

- The custom `CustomDataset` returns indices only; the loop slices rows by index (saves memory, avoids keeping the whole corpus tokenized in VRAM)
- Optimizer `AdamW(lr=1e-5)`, loss `CrossEntropyLoss`, `batch_size=2`, `drop_last=True`, `shuffle=True`
- After each epoch, average loss and `torchmetrics.Accuracy(task="multiclass", num_classes=2)` are computed on the held-out split
- Train-set size switches per dataset (the notebook keeps each dataset's `earlyStopAtTrainBatchIdx` / `earlyStopAtValBatchIdx` as commented presets: LIAR 3400/299, Twitter 850/100)
- Weight export: `model.save_pretrained("train_model")`, `lora_model.save_pretrained("./train_lora")`

### 6.5 Experimental Environment

| Item | Value |
| --- | --- |
| Server | Google Colab |
| GPU | A100 40GB |
| RAM / SSD | 83GB / 166GB |
| Model | `togethercomputer/Llama-2-7B-32K-Instruct` |
| Key dependencies | `transformers==4.34.1`, `llmtuner==0.1.3`, `bitsandbytes>=0.39.0`, `peft`, `torchmetrics`, `flash-attn` (A100/H100 only) |

---

## 7. Results

### 7.1 Cross-Dataset Summary (best within 12 epochs)

| Model | LIAR | COVID-19 | FakeNews Challenge |
| --- | --- | --- | --- |
| **LLaMA2 + LoRA (this work)** | **63.98%** | **95.33%** | **96.66%** |
| SVM | – | 93.46% | – |
| KnowBert-W+W | 28.95% | – | – |
| Naive Bayes | – | – | 93.73% |
| Decision Tree | – | – | 99.55% |

![Peak accuracy vs. prior methods](docs/results_comparison.png)

### 7.2 Per-Epoch Curve on the FakeNews Dataset (actual notebook output)

| Epoch | Loss | Accuracy |
| --- | --- | --- |
| 1 | 0.3529 | 0.8433 |
| 2 | 0.1736 | 0.9367 |
| 3 | 0.1661 | 0.9567 |
| 4 | 0.1717 | 0.9567 |
| 5 | 0.1771 | 0.9533 |
| 6 | 0.1614 | **0.9667** |
| 7–12 | 0.162 → 0.201 | 0.9633 (flat) |

![Training curves on three datasets over 12 epochs](docs/training_curves.png)

Statistics: max 0.9667, min 0.8433, mean 0.9494, std 0.0344. Accuracy plateaus from epoch 3 while loss drifts slowly upward — a textbook small-sample overfitting signature, so 5–6 epochs would be enough.

### 7.3 Interpretation

- **Data quality sets the ceiling**: FakeNews Challenge articles have complete narrative and argumentative structure, where the LLM's contextual modeling pays off; LIAR consists of single-sentence political claims whose labels are themselves subjective, so deciding truth from ~100 words is hard.
- **The advantage is not universal**: Decision Tree (99.55%) beats LLaMA2 on long articles, showing that lexical features alone suffice there and the LLM gain is limited.
- **Cost constraints**: training needs A100-class VRAM, and inference resource usage and concurrency remain bottlenecks in deployment.

---

## 8. How to Run

1. **Environment**: a CUDA GPU is required (`flash-attn` supports A100/H100 only; skip that install on other cards). Run the `pip install` lines in the first cell one by one.
2. **Model**: the first run pulls `togethercomputer/Llama-2-7B-32K-Instruct` from HuggingFace (~13GB fp16); HF access is required (in mainland China, use the ModelScope copy or mirrored weights).
3. **Data**: `liar_*.csv`, `tweet_Constraint_Train.csv` and `long_fake_news_after_summerize.csv` are already committed and ready to use. Cells 7 and 19 only *regenerate* data and can be skipped (cell 19 additionally needs `long_True.csv` / `long_Fake.csv`).
4. **Order**: run cells in sequence — load model → LoRA → cleaning functions → load data (choose one of cells 8 / 15 / 22) → cleaning → DataLoader → training → score printing → weight export.
5. **Switching datasets**: change `data_twitter` / `eval_data_twitter` in cell 8 and correspondingly update `earlyStopAtTrainBatchIdx` / `earlyStopAtValBatchIdx` in cell 12 (three commented presets are provided).
6. **Caution**: cell 16 does `del model, tokenizer` to free VRAM, but the `save_pretrained` cells come *after* it — if you want the weights saved, move the save cells ahead of the release cell.

---

## 9. Future Directions and Research Hotspots

Ordered by how directly each one builds on this codebase.

| Direction | Concrete angle | How to hook it into this repo |
| --- | --- | --- |
| **① Next-generation parameter-efficient tuning** | QLoRA 4-bit, DoRA, AdaLoRA (adaptive rank), LoRA+ with layered learning rates | Swap `LoraConfig` and quantized loading; 7B drops from 40GB to 24GB-class GPUs |
| **② Long text without summarization** | The model already has a 32K context — use sliding-window segmentation with hierarchical attention / paragraph-level aggregation, or fine-tune long-context directly | Replace `summarize_text`, train on raw articles, and run an A/B of summarized vs. raw |
| **③ RAG and fact verification** | Retrieve Wikipedia, authoritative media or Google Fact Check and judge "does the evidence support the claim" instead of "does it read like fake news" | Add an `evidence` column beside `text` and reframe as NLI-style 3-way classification (support / refute / no info) |
| **④ Explainability and reasoning chains** | Emit a rationale plus the decisive evidence sentences, with token-attribution visualization | Keep the classification head and add a rationale head for multi-task training, or switch to `LlamaForCausalLM` for generated rationales |
| **⑤ Multimodal fake news** | Image–text consistency checks, video + subtitle cross-modal detection (SpotFake-style) | Replace the text tower with CLIP's text encoder and add an image tower; keep the binary skeleton |
| **⑥ Cross-domain and cross-lingual** | LIAR → COVID domain transfer; low-resource few-shot for Chinese and Malay | Three heterogeneous domains are already in hand, ideal for domain-adaptation experiments |
| **⑦ Adversarial robustness** | Paraphrase attacks, style-transfer attacks (rewriting fake news in news style), adversarial training | Insert an attack module after cleaning and measure the accuracy drop before and after |
| **⑧ Standardized evaluation** | Add F1 / macro averages / calibration error (ECE) / confusion matrices with confidence intervals | Accuracy is currently the only metric — the easiest gap to close |
| **⑨ AIGC text detection** | Detect machine-generated content (watermarks, perplexity features, C2PA provenance) | Same pipeline, new labels: human-written vs. machine-written binary classification |
| **⑩ Human-in-the-loop workflow** | Model proposes candidates, human fact-checkers review; quantify cost and accuracy gain per thousand items | A deployment-layer extension, decoupled from training |

**Easiest place to start producing results**: **QLoRA quantization + adding F1/macro metrics + the no-summarization long-text A/B** — all three are a few dozen lines of change on the existing notebook, and together they naturally form the experimental chapter of a short paper: one gives an engineering win on VRAM, the other yields a testable claim about whether summarization hurts accuracy.

---

## 10. References (Selected)

- Dai, Z., et al. *LLaMA: Open and Efficient Foundation Language Models*. NeurIPS, 2022.
- Hu, E. J., et al. *LoRA: Low-Rank Adaptation of Large Language Models*. arXiv:2106.09685, 2021.
- Wang, W. Y. *"Liar, Liar Pants on Fire": A New Benchmark Dataset for Fake News Detection*. ACL, 2017.
- Patwa, P., et al. *Constraint@AAAI2021 - COVID19 Fake News Detection in English*. 2021.
- Vaswani, A., et al. *Attention is all you need*. NeurIPS, 2017.

The full list of 61 references is in `Final_report_xuhuajie_for_resherch.docx`.

---

## 11. License

The code and documentation in this repository are released under the **MIT License** — see [LICENSE](LICENSE). You may use, modify and redistribute them freely while keeping the copyright notice.

Two third-party constraints still apply:

- The pretrained weights `togethercomputer/Llama-2-7B-32K-Instruct` are governed by the **Meta Llama 2 Community License**; commercial use requires checking those terms separately.
- `liar_*.csv`, `tweet_Constraint_Train.csv` and the FakeNews Challenge articles remain the property of their respective publishers; they are included here for academic reproduction only.

