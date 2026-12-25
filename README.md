# llama2fakenews_lora

**中文** | [English](README_EN.md)

[![License: MIT](https://img.shields.io/badge/License-MIT-2E7D6B.svg?style=flat-square)](LICENSE) ![Python](https://img.shields.io/badge/Python-3.10-21567B.svg?style=flat-square) ![PyTorch](https://img.shields.io/badge/PyTorch-2.x-21567B.svg?style=flat-square) ![Model](https://img.shields.io/badge/Model-LLaMA2--7B-16202B.svg?style=flat-square) ![PEFT](https://img.shields.io/badge/PEFT-LoRA%20r%3D16%20%C2%B7%200.10%25-8C5A3B.svg?style=flat-square) ![Datasets](https://img.shields.io/badge/Datasets-3-6B7785.svg?style=flat-square)

用 **LLaMA2-7B + LoRA** 做英文假新闻二分类检测（真实 / 虚假）的复现工程，配套 UUM 硕士研究报告《AN IMPROVED LARGE LANGUAGE MODEL FOR FAKE NEWS RECOGNITION SYSTEM》的实验代码与数据。

- 模型：`togethercomputer/Llama-2-7B-32K-Instruct`，套 `LlamaForSequenceClassification`（num_labels=2）+ PEFT/LoRA
- 训练：AdamW（lr=1e-5）、CrossEntropyLoss、batch_size=2、12 个 epoch，每个 epoch 在留出集上算 accuracy
- 结果：FakeNews Challenge 长新闻集最高 **96.66%**，COVID-19 推文集 **95.33%**，LIAR 政治陈述集 **63.98%**

---

## 1. 研究背景与目标

假新闻检测在 NLP 中是重要方向，但存在三个现实困难：高质量标注数据稀缺；隐私与伦理限制导致数据可用性差；真假样本比例失衡。此外，传统方法难以同时理解"整体叙事"与"具体语境"。

论文提出用大语言模型（LLaMA2-7B）做序列分类，并通过 LoRA 在有限的 GPU 资源下完成微调。研究目标有三条：

1. 构建/整合一套可用于假新闻检测的基准数据集（长文本 + 短文本 + 社交媒体推文）；
2. 基于 LLM 微调，实现一个假新闻检测系统；
3. 评估该模型的性能，并与既有方法（SVM、KnowBert-W+W、朴素贝叶斯、决策树等）对比。

**核心结论**：LoRA 微调后的 LLaMA2 在领域内高质量数据上优于既有方法（长新闻集 96.66%、COVID-19 集 95.33%，对照的 SVM 在 COVID-19 上为 93.46%、KnowBert-W+W 在 LIAR 上为 28.95%），但在 LIAR 这类短、口语化且标签噪声大的政治陈述上表现较差（63.98%），说明 LLM 假新闻识别的效果高度依赖数据类型与标注质量；同时训练与部署侧仍受 GPU/CPU/内存资源及并发能力的约束。

---

## 2. 技术亮点与意义（本项目**已在代码里落地**的部分）

### 2.1 亮点速览

| # | 技术亮点 | 代码落点 | 意义 |
| --- | --- | --- | --- |
| 1 | **LoRA 只训练 0.10% 参数完成 7B 模型的任务适配** | cell 4 `LoraConfig` + `get_peft_model` | 把 7B 微调从"多卡"降到**单卡 A100 40GB 可跑**，成本降 3 个数量级 |
| 2 | **序列分类头替代生成式 prompt** | cell 3 `LlamaForSequenceClassification(num_labels=2)` | 一次前向出 logits，比"让模型生成真/假"**快且稳定**，可直接算交叉熵 |
| 3 | **索引式延迟取数**：Dataset 只吐下标，循环里才切片 + tokenize | cell 10 / 12 `CustomDataset` | 全量 token 化不驻留显存，**batch_size=2 也能喂长文本** |
| 4 | **长文本两段式压缩**：摘要 pipeline + 词数截断兜底 | cell 20 `summarize_text` | 突破论文自述的**约 400 词 OOM 边界**，长新闻首次进入 LLM 分类 |
| 5 | **三套异构数据统一到同一二分类口径** | cell 7 / 15 / 19 | 同一模型、同一套超参横评三类数据，兑现"构建基准集"的研究目标 |
| 6 | **逐 epoch 落盘 loss/acc 并出图** | cell 12–13 `score_nums` / `showimage` | 直接产出论文 Figure 4.1–4.3 与逐轮表，**实验可追溯** |

### 2.2 逐条展开

**① LoRA 低秩适配：让 7B 微调"消费得起"**

把低秩旁路只注入注意力层的 `q_proj` / `v_proj`（`r=16, alpha=16, dropout=0.1`），并冻结主干；`modules_to_save=["classifier"]` 让新初始化的分类头随 LoRA 一起保存。按 LLaMA2-7B 结构估算，可训练参数约 **682 万**，占 **6.74B 总量的 0.10%**。

> **意义**：论文原话的限制是"computational resource limitations"。LoRA 把这个限制从硬门槛变成软约束——**不重训主干、不动原始权重、产出仅几十 MB 的适配器**，使中小机构或个人研究者也能在垂直领域复现一次 7B 级实验。这也是论文最主要的**工程性贡献**（LoRA 本身是已有技术，此处是有效的组合与验证，而非新算法）。

**② 用分类头而不是 prompt 做判别**

`transformers` 的 `LlamaForSequenceClassification` 直接接 `CrossEntropyLoss`，输出 2 维 logits 后 `argmax`。论文还交代了两处选型理由：ChatGLM2 在 transformers 里**没有对应的分类类**，故排除；ChatGPT 接口**有额外费用**，故不用。

> **意义**：判别式改造把"假新闻检测"从开放式生成收敛为标准监督分类问题，**指标可算、结果可比、推理可控**，也为后续换 13B/70B 保留了同一套训练骨架。

**③ 索引式延迟取数：显存友好型数据管线**

`CustomDataset.__getitem__` 只返回 `np.array([idx])`，真正的文本切片、`tokenizer(..., truncation=True, padding=True)` 与 `.to(device)` 全部放在训练循环内完成。

> **意义**：这是 **batch_size=2 还能跑通的前提**——若预先 token 化全量 1 万条样本，显存会在训练开始前就被吃掉。该写法把显存占用从"数据集规模"解耦为"batch 规模"，是资源受限场景下的关键工程技巧。

**④ 长文本压缩：把"读不下"变成"读得下"**

>200 词的样本先送 `pipeline("summarization")`（`max_length=200, min_length=60, length_penalty=2.0, max_time=120`）；摘要抛异常时**回退为取前 199 词**，不足 200 词原样返回。

> **意义**：论文明确指出"超过约 400 词会 GPU 显存溢出"。摘要模块不只是预处理，而是**让长文本任务在 40GB 卡上成立的必要条件**；两级兜底保证单条脏数据不会中断整轮训练。代价是信息有损（可改滑窗分段 + 段落级聚合来缓解）。

**⑤ 异构数据集统一口径：从"三个数据集"到"一个基准"**

| 源数据 | 原始标签 | 折叠规则 |
| --- | --- | --- |
| LIAR | 6 级（false / half-true / mostly-true / true / barely-true / pants-fire） | `0/4/5 → 0`，`1/2/3 → 1` |
| COVID-19 推文 | `real` / `fake` | `real → 1`，`fake → 0` |
| FakeNews Challenge | 长短不一的新闻正文 | 真 `1` / 假 `0`，各抽 1000 条 |

统一为 `text` + `Type` 两列后，**同一模型、同一超参、同一评估函数**可在三类数据上横评。

> **意义**：这正是研究目标①"合成一个可用于假新闻检测的基准数据集"的落地形态。它同时暴露了论文最有价值的发现——**同一模型在三个集上分别是 96.66% / 95.33% / 63.98%，跨度 33 个百分点**，说明"假新闻检测"不是一个单一能力，而是随文本长度、语境完整度与标注主观性剧烈变化的能力集合。

**⑥ 训练全过程可追溯**

逐 epoch 记录 `loss_nums` / `score_nums`，用 `showimage` 落盘 `Loss.png` / `Accuracy.png`，并在 cell 13 打印 max / min / mean / std。

> **意义**：论文的逐轮表与三张曲线图（Figure 4.1–4.3）直接来源于此，**结果不是单点汇报而是全轨迹汇报**——这也让"第 3 轮就到平台期、之后 loss 上升"的过拟合特征得以被看见（见 7.2）。

### 2.3 学术意义：一个"有边界的正向结论"

- **正向**：在长新闻与疫情推文这类**语境完整、标注相对客观**的数据上，LoRA-LLaMA2 分别达到 96.66% 与 95.33%，**高于 SVM（93.46%）与 KnowBert-W+W（28.95%）**，验证了"参数高效微调 + 大模型语义先验"在垂直领域假新闻识别上的可行性。
- **边界（论文同样如实报告）**：LIAR 仅 63.98%——短句政治陈述缺乏可验证上下文；长新闻集上**决策树 99.55% 反超 LLaMA2**，说明该数据集"词面特征已足够"，LLM 的增益并非无条件成立。
- **可推广价值**：结论落在"**数据质量与任务形态决定 LLM 增益上限**"这一可检验的判断上，比单纯刷高一个数字更有参考价值；配套的 LoRA 配置、压缩策略与索引式数据管线，构成一套**可在单卡复用的低成本基线**。

---

## 3. 这个项目值得一看的地方

**一句话**：一张 A100、一个 notebook、三份现成数据，就能跑出一条 96.66% 的假新闻检测基线，并且清楚知道它在哪类数据上会失效。

| 亮点 | 具体是什么 | 对你的用处 |
| --- | --- | --- |
| **单卡可跑** | LoRA 只训练 0.10% 参数，Colab A100 40GB 即可完成 7B 微调 | 没有多卡集群也能做 7B 实验，试错成本低 |
| **数据开箱即用** | LIAR / COVID-19 推文 / FakeNews Challenge 三套数据已折叠标签、统一成 `text` + `Type` 两列并入库 | 省掉找数据、对齐标签口径的前期工作 |
| **分数可直接引用** | 96.66% / 95.33% / 63.98% 三组结果 + 5 个基线（SVM、KnowBert-W+W、Naive Bayes、Decision Tree）对照表 | 可直接搬进论文或汇报的对比表，不必再自己找 baseline |
| **代码即文档** | 25 个 cell 按"装环境 → 加载模型 → 清洗 → 训练 → 出图 → 存权重"线性排列，切换数据集只改 2 个变量 | 照着 cell 顺序点一遍就能复现，不用通读整个仓库 |
| **论文素材成套** | 中英双语 README + 39 页答辩 PDF + 完整研究报告 DOCX + MIT 许可 | 可直接当毕业设计 / 课程项目的骨架复用 |
| **可迁移到自己领域** | 只要准备 `text` + `Type` 两列数据（医疗谣言、金融传闻、电商刷评、舆情），改 data cell 即可微调 | 换领域几乎零改代码 |
| **连"失败"也有价值** | 如实报告 LIAR 仅 63.98%、长新闻上决策树反超——说明 LLM 增益存在边界 | 写讨论章节时有真实的负结果可写，而不是只报喜 |

**适合谁**：想入门 LLM 微调的学生（有完整可跑的最小闭环）、需要一条可复现基线的论文作者（有对照数据与逐轮轨迹）、要做谣言或假新闻识别原型的工程师（有现成数据口径与推理管线）。

---

## 4. 目录结构

| 文件 | 说明 |
| --- | --- |
| `llmfakenews.ipynb` | 主实验 notebook：环境安装 → 模型加载 → LoRA 配置 → 数据清洗/构造 → 训练评估 → 保存权重 |
| `Fake News Detection using LLaMA222.pdf` | 论文答辩演示稿（39 页），含实验环境、逐 epoch 结果、跨数据集汇总与讨论 |
| `Final_report_xuhuajie_for_resherch.docx` | 最终研究报告全文（Abstract / 文献综述 / 方法论 / 参考文献） |
| `liar_train.csv` / `liar_validation.csv` / `liar_test.csv` | LIAR 数据集，已折叠为二分类 |
| `tweet_Constraint_Train.csv` | COVID-19 假新闻推文数据（Constraint@AAAI2021），原始 `real`/`fake` 标签 |
| `long_fake_news_after_summerize.csv` | FakeNews Challenge 长新闻经**摘要压缩后**的成品训练集（2000 条，1:1 平衡） |
| `README.md` / `README_EN.md` | 中文 / 英文文档 |
| `docs/*.png` | README 用图与封面：12 轮训练曲线、峰值准确率对比、三版社交预览图（深色 / 浅色 / 学术风），对应 `docs/*.py` 可重新生成 |
| `LICENSE` | MIT 许可协议 |
| `.gitignore` | 排除 IDE、缓存、模型权重与训练产物 |

> 注意：notebook 中读取的 `./long_True.csv`、`./long_Fake.csv`（长新闻原始数据）**未包含在仓库中**，只有摘要后的 `long_fake_news_after_summerize.csv`。若要重跑摘要环节，需自备这两个文件。

---

## 5. 数据集与标签口径

| 数据集 | 文件 | 规模 | 原始标签 | 本项目口径 |
| --- | --- | --- | --- | --- |
| LIAR（ActiveLoop AI 版，HF `load_dataset("liar")`） | `liar_*.csv` | train 10,269 / val 1,284 / test 1,283 | 0=false, 1=half-true, 2=mostly-true, 3=true, 4=barely-true, 5=pants-fire | `0/4/5 → 0`（假），`1/2/3 → 1`（真）；train 正类 5,772、负类 4,497 |
| COVID-19 Fake News（Constraint@AAAI2021） | `tweet_Constraint_Train.csv` | 6,420 | `real` / `fake` | `real → 1`，`fake → 0`；实测 3,360 real / 3,060 fake |
| FakeNews Challenge 长新闻 | `long_fake_news_after_summerize.csv` | 2,000 | 长文（多数 >200 词，部分 >800 词） | 真 `1` / 假 `0`，各 1,000，`random_state=999` 抽样 |

三个数据集最终统一成 `text` + `Type`（0/1）两列。LIAR 三个 CSV 由 notebook 第 7 个 cell 直接从 HuggingFace 下载并改写生成（因此文件首列是一个多余的行号索引列）。

---

## 6. 方法细节

### 6.1 文本清洗（4 个级联规则）

对 `text` 列依次执行：

1. `basic_cleaning`：去掉 `http://www.xxx.com` 形式的链接、去掉所有非英文字母与空白字符、把 `****` 形式的脏词替换为 `swear`；
2. `remove_emoji`：按 Unicode 区间（1F600–1F64F、1F300–1F5FF、1F680–1F6FF、1F1E0–1F1FF、2702–27B0、24C2–1F251）去表情符号；
3. `remove_html`：`<.*?>` 去 HTML 标签；
4. `remove_multiplechars`：`(.)\1{3,}` → `\1`，压缩 4 个以上的重复字符。

### 6.2 长文本摘要压缩（关键工程点）

LLaMA2 在 Colab A100 40GB 上处理约 400 词以上文本会显存溢出，因此超过 200 词的样本用 `transformers.pipeline("summarization")` 压缩：

- 参数：`max_length=200, min_length=60, length_penalty=2.0, max_time=120`
- 兜底：摘要抛异常时直接取前 199 个词；不足 200 词则原样返回

### 6.3 LoRA 配置

```python
LoraConfig(
    r=16,
    lora_alpha=16,
    target_modules=["q_proj", "v_proj"],   # 只注入注意力 Q/V 投影
    lora_dropout=0.1,
    bias="none",
    modules_to_save=["classifier"],        # 分类头随 LoRA 一起保存
)
```

分类模型加载要点：`torch_dtype=torch.float16`、`device_map='cuda:0'`、`num_labels=2`；tokenizer `use_fast=False`、`trust_remote_code=True`、`padding_side="left"`、`pad_token="<|endoftext|>"`，并 `resize_token_embeddings`。

### 6.4 训练与评估

- 自定义 `CustomDataset` 只返回索引，真实取数在训练循环里按索引切片（省内存，避免把全量 token 化后驻留显存）
- 优化器 `AdamW(lr=1e-5)`，损失 `CrossEntropyLoss`，`batch_size=2`、`drop_last=True`、`shuffle=True`
- 每 epoch 结束后在留出集上算平均 loss 与 `torchmetrics.Accuracy(task="multiclass", num_classes=2)`
- 训练集规模按数据集切换（notebook 里以注释形式保留了各数据集的 `earlyStopAtTrainBatchIdx` / `earlyStopAtValBatchIdx`：LIAR 3400/299，Twitter 850/100）
- 权重导出：`model.save_pretrained("train_model")`、`lora_model.save_pretrained("./train_lora")`

### 6.5 实验环境

| 项 | 值 |
| --- | --- |
| 服务器 | Google Colab |
| GPU | A100 40GB |
| RAM / SSD | 83GB / 166GB |
| 模型 | `togethercomputer/Llama-2-7B-32K-Instruct` |
| 关键依赖 | `transformers==4.34.1`、`llmtuner==0.1.3`、`bitsandbytes>=0.39.0`、`peft`、`torchmetrics`、`flash-attn`（仅 A100/H100 可用） |

---

## 7. 实验结果

### 7.1 跨数据集汇总（12 epoch 内最优）

| 模型 | LIAR | COVID-19 | FakeNews Challenge |
| --- | --- | --- | --- |
| **LLaMA2 + LoRA（本工作）** | **63.98%** | **95.33%** | **96.66%** |
| SVM | – | 93.46% | – |
| KnowBert-W+W | 28.95% | – | – |
| Naive Bayes | – | – | 93.73% |
| Decision Tree | – | – | 99.55% |

![与既有方法的峰值准确率对比](docs/results_comparison.png)

### 7.2 FakeNews Dataset 逐 epoch 曲线（notebook 实际输出）

| Epoch | Loss | Accuracy |
| --- | --- | --- |
| 1 | 0.3529 | 0.8433 |
| 2 | 0.1736 | 0.9367 |
| 3 | 0.1661 | 0.9567 |
| 4 | 0.1717 | 0.9567 |
| 5 | 0.1771 | 0.9533 |
| 6 | 0.1614 | **0.9667** |
| 7–12 | 0.162 → 0.201 | 0.9633（持平） |

![三个数据集 12 轮训练曲线](docs/training_curves.png)

统计：最高 0.9667，最低 0.8433，均值 0.9494，标准差 0.0344。第 3 个 epoch 起准确率就进入平台期，之后 loss 缓慢上升——典型的小样本过拟合信号，训练轮数可以砍到 5–6 轮。

### 7.3 现象解读

- **数据质量决定上限**：FakeNews Challenge 长新闻有完整的叙事与论证结构，LLM 的上下文建模优势能发挥；LIAR 是单句政治声明、标签本身带主观判定，模型难以从 100 余词的陈述里判定真伪。
- **优势不是全面的**：长新闻上决策树（99.55%）反超 LLaMA2，说明在该数据集上"词面特征"已足够，LLM 的增益有限。
- **成本约束**：训练需 A100 级显存，部署时推理的资源占用与并发仍是瓶颈。

---

## 8. 如何运行

1. **环境**：需要 CUDA GPU（`flash-attn` 仅支持 A100/H100，其他卡需跳过该条安装）。逐条执行 notebook 第 1 个 cell 的 `pip install`。
2. **模型**：首次运行会从 HuggingFace 拉取 `togethercomputer/Llama-2-7B-32K-Instruct`（约 13GB fp16），需可访问 HF（国内可换 ModelScope 同名或镜像权重）。
3. **数据**：仓库内已带 `liar_*.csv`、`tweet_Constraint_Train.csv`、`long_fake_news_after_summerize.csv`，可直接起飞；第 7、19 个 cell 属于"重新生成数据"，可跳过（第 19 个 cell 需要额外的 `long_True.csv` / `long_Fake.csv`）。
4. **顺序**：按 cell 依次执行——加载模型 → LoRA → 清洗函数 → 读数据（第 8/15/22 cell 三选一）→ 清洗 → DataLoader → 训练 → 打印分数 → 保存权重。
5. **切换数据集**：改第 8 cell 里 `data_twitter` / `eval_data_twitter` 的取值，并同步改第 12 cell 的 `earlyStopAtTrainBatchIdx` / `earlyStopAtValBatchIdx`（notebook 中已写好三套注释配置）。
6. **注意**：训练结束后第 16 cell 会 `del model, tokenizer` 释放显存，之后才 `save_pretrained`——若要保存权重，把保存 cell 提到释放 cell 之前。

---

## 9. 未来研究方向与热点

按"与本项目的衔接度"排序，越靠前越容易在现有代码上直接做起。

| 方向 | 具体切入点 | 怎么接到本项目 |
| --- | --- | --- |
| **① 下一代参数高效微调** | QLoRA 4bit、DoRA、AdaLoRA（秩自适应）、LoRA+ 分层学习率 | 替换 `LoraConfig` 与量化加载，把 7B 从 40GB 显存压到 24GB 级显卡 |
| **② 长文本不再靠摘要** | 模型本身已有 32K 上下文，可改滑窗分段 + 层次注意力 / 段落级聚合，或直接长上下文微调 | 替换 `summarize_text`，用原文训练，做"摘要 vs 不摘要"的 A/B 对照 |
| **③ RAG + 事实核查** | 检索维基、权威媒体、Google Fact Check，让模型判断"证据是否支持该陈述"，而非"像不像假新闻" | 在 `text` 旁加 `evidence` 列，改造成 NLI 式三分类（支持 / 反驳 / 无信息） |
| **④ 可解释性与推理链** | 输出判定理由与关键证据句，配合 token attribution 可视化 | 保留分类头，另加解释头做多任务，或换 `LlamaForCausalLM` 生成理由 |
| **⑤ 多模态假新闻** | 图文一致性校验、视频 + 字幕的跨模态检测（SpotFake 一类路线） | 文本塔换 CLIP 文本端，加图像塔，二分类骨架保留 |
| **⑥ 跨域与跨语言** | LIAR → COVID 的域迁移、中文与马来语低资源 few-shot | 手头已有三个异构域，天然可做 domain adaptation 实验 |
| **⑦ 对抗鲁棒性** | 改写攻击、风格迁移攻击（把假新闻改写成新闻体）、对抗训练 | 在清洗后插一个 attack 模块，测攻击前后的 accuracy 落差 |
| **⑧ 评测规范化** | 补 F1 / 宏平均 / 校准误差 ECE / 混淆矩阵，并报告置信区间 | 当前只有 Accuracy，是最容易补齐的一块 |
| **⑨ AIGC 文本检测** | 检测大模型生成内容（水印、困惑度特征、来源追溯 C2PA） | 同一套管线换标签，做"人写 vs 机写"二分类 |
| **⑩ 人机协同流程** | 模型出候选 + 人工核查员复核，核算每千条的成本与准确率增益 | 部署层扩展，与训练解耦 |

**最容易出成果的起点**：**QLoRA 量化 + 补齐 F1/宏平均 + 长文本不摘要对照**这三件事都在现有 notebook 上改几十行即可，且天然构成一篇短论文的实验章节——既有"更省显存"的工程收益，又有"摘要是否损伤精度"的可检验结论。

---

## 10. 参考文献（节选）

- Dai, Z., et al. *LLaMA: Open and Efficient Foundation Language Models*. NeurIPS, 2022.
- Hu, E. J., et al. *LoRA: Low-Rank Adaptation of Large Language Models*. arXiv:2106.09685, 2021.
- Wang, W. Y. *"Liar, Liar Pants on Fire": A New Benchmark Dataset for Fake News Detection*. ACL, 2017.
- Patwa, P., et al. *Constraint@AAAI2021 - COVID19 Fake News Detection in English*. 2021.
- Vaswani, A., et al. *Attention is all you need*. NeurIPS, 2017.

完整 61 条参考文献见 `Final_report_xuhuajie_for_resherch.docx`。

---

## 11. 许可协议

本仓库代码与文档以 **MIT License** 发布，见 [LICENSE](LICENSE)，可自由使用、修改与分发（保留版权声明）。

需要注意两点第三方约束：

- 预训练权重 `togethercomputer/Llama-2-7B-32K-Instruct` 受 **Meta Llama 2 Community License** 约束，商用需另行确认条款；
- `liar_*.csv`、`tweet_Constraint_Train.csv` 及 FakeNews Challenge 长新闻的版权归各自数据发布方所有，本仓库仅做学术复现使用。

