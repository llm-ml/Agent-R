<div align="center">

# Agent-R

### Making More Evidence Matter in Agentic Multi-Path Recommendation

**Preprint · 2026**

[![Status](https://img.shields.io/badge/Status-Preprint-6366F1?style=for-the-badge)](#overview)
[![Agents](https://img.shields.io/badge/Agents-Memory%20%7C%20Planning%20%7C%20Ranking-0F766E?style=for-the-badge)](#method)
[![Adaptation](https://img.shields.io/badge/Training-LoRA%20%2B%20Residual%20Head-D97706?style=for-the-badge)](#training)
[![Demo](https://img.shields.io/badge/Data-Demo%20Bundles-2563EB?style=for-the-badge)](https://drive.google.com/drive/folders/1jvZo-w_aag9UolFQHr3U_6nLoDtu-4MW?usp=sharing)

<p>
  <b>More evidence. More deliberate decisions.</b><br/>
  Agent-R turns heterogeneous recommendation evidence into personalized decisions<br/>
  by deciding <i>what to consider</i> and <i>what to prioritize</i>.
</p>

<p>
  <a href="#overview">📌 Overview</a> &nbsp;·&nbsp;
  <a href="#method">🧭 Method</a> &nbsp;·&nbsp;
  <a href="#datasets">📦 Data</a> &nbsp;·&nbsp;
  <a href="#setup">⚙️ Setup</a> &nbsp;·&nbsp;
  <a href="#running">🚀 Run</a> &nbsp;·&nbsp;
  <a href="#training">🧠 Training</a> &nbsp;·&nbsp;
  <a href="#configuration">🎛️ Configuration</a> &nbsp;·&nbsp;
  <a href="#contact">💬 Contact</a> &nbsp;·&nbsp;
  <a href="#citation">📖 Citation</a>
</p>

</div>

---

<a id="overview"></a>
## 📌 Overview

Modern recommender systems combine specialized pathways—collaborative, semantic, memory-based, and popularity-based retrieval—to capture different aspects of user preference. LLMs offer contextual understanding on top of these pathways, but **richer evidence does not automatically become a better decision**.

Under a limited candidate budget, relevant items from complementary pathways may be excluded before ranking. Even when retrieved, they may remain under-ranked because their relevance depends on contextual preferences that existing scores do not capture.

**Agent-R** connects two complementary processes:

| 🧩 Candidate Consideration | 🎯 Contextual Preference Refinement |
|---|---|
| **What should enter the candidate slate?** | **What should receive higher priority?** |
| A frozen Planning Agent coordinates multi-path evidence; a deterministic executor admits candidates under a budget. | A frozen Memory Agent summarizes user preferences; a trainable Ranking Agent adds bounded contextual residuals to the inherited prior. |

For single-target evaluation, this decision-centric view separates two factors:

$$
\mathrm{Recall@}k
= \underbrace{\Pr(y_u \in C_u)}_{\text{Candidate Availability}}
\times \underbrace{\Pr(y_u \in \pi_u[:k]\mid y_u\in C_u)}_{\text{Ranking Utilization}},
\qquad k\leq |C_u|.
$$

Here, $C_u$ is the candidate slate, $\pi_u$ is its final ordering, and $y_u$ is the held-out target. The first process controls availability; the second controls how effectively the available evidence is used.

This repository provides the official implementation of **Agent-R: Making More Evidence Matter in Agentic Multi-Path Recommendation**.

<a id="abstract"></a>
## 📝 Abstract

> Modern recommender systems leverage heterogeneous recommendation pathways to capture different aspects of user preferences, while large language models (LLMs) offer new opportunities for contextual understanding and personalized decision-making. However, richer recommendation evidence does not necessarily translate into better recommendations: relevant items may be overlooked during candidate selection, while retrieved items may remain under-ranked due to insufficient contextual preference modeling. This raises a central challenge for agentic multi-path recommendation: how to effectively coordinate heterogeneous recommendation evidence and translate it into personalized decisions. To address this challenge, we propose Agent-R, a multi-agent recommendation framework that connects two complementary processes: candidate consideration and contextual preference refinement. Specifically, a Planning Agent coordinates heterogeneous recommendation pathways to adapt candidate selection under a fixed budget, while a Ranking Agent leverages user memory, contextual information, and existing recommendation signals to refine personalized rankings.

---

<a id="features"></a>
## ✨ Design Highlights

- **Evidence with a common scale.** Path-specific rank support, cross-path agreement, and preference compatibility are aligned using validation-based isotonic calibration.
- **Coordination through constrained policies.** The Planning Agent emits user-specific `down / neutral / up` trust adjustments. A deterministic executor applies them to evidence channels and builds the slate.
- **Budgeted candidate adaptation.** Reference candidates are retained, complementary candidates are admitted, and remaining slots are filled from the reference route. Retention and admission budgets are tunable.
- **Short-term and long-term memory.** The Memory Agent extracts compact user preferences from training-history evidence for contextual ranking.
- **Prior-guided residual ranking.** The Ranking Agent scores each user–candidate pair with a bounded correction.
- **Focused agent fine-tuning.** The Ranking Agent uses LoRA, a scalar scoring head, and a listwise objective. Memory and Planning use frozen LLMs; retrieval models stay fixed during agent refinement.
- **Cacheable coordination and non-generative ranking.** Memory and planning outputs can be cached. Ranking uses one scoring forward pass per candidate, without generating recommendation text.

<a id="method"></a>
## 🧭 From Retrieval Evidence to Personalized Decisions

```mermaid
flowchart LR
    H[Training history + item metadata] --> R[Multi-path retrieval]
    R --> D[Retrieval diagnostics]
    D --> P[Planning Agent]
    R --> E[Candidate Executor]
    P -->|Discrete evidence policy| E
    E --> C[Frozen candidate slate + ranking prior]
    H --> M[Memory Agent]
    M -->|Short-term + long-term preferences| S[Residual Ranking Agent]
    C --> S
    S --> O[Personalized recommendation order]
```

### Five pathways, three agent roles

| Component | Implementation | Role |
|---|---|---|
| Collaborative pathways | NCL and DiffRec via RecBole | Provide collaborative candidates; validation selects the reference route |
| Semantic pathway | `Qwen/Qwen3-Embedding-4B` | Retrieve items from recent-history semantics |
| Memory retrieval pathway | Mem-Ret with `intfloat/e5-base-v2` | Retrieve items using rule-based short-term and long-term memory queries |
| Popularity pathway | Training-interaction frequency | Supply popularity evidence |
| Memory Agent | `Qwen/Qwen2.5-7B-Instruct` | Generate structured preference memory for ranking |
| Planning Agent | `Qwen/Qwen2.5-7B-Instruct` | Coordinate evidence using retrieval diagnostics |
| Ranking Agent | `Qwen/Qwen2.5-7B-Instruct` + LoRA + scoring head | Learn bounded residual scores over the frozen slate |

**Implementation note.** Mem-Ret's rule-based retrieval memory and the LLM Memory Agent are separate components. The latter supplies the Ranking Agent's user profile. The slate size defaults to **50**, while its retained-reference count, complementary budget, and total size are configurable. Reordering preserves the candidate set and therefore its Recall at the full slate depth.

---

<a id="datasets"></a>
## 📦 Datasets & Demo Access

### Original benchmark data

We do not own the copyrights to third-party datasets or grant redistribution rights over their original contents. We do not redistribute the full original benchmark collections. Please obtain the original datasets directly from their providers and follow the corresponding access terms and attribution requirements.

| Dataset | Domain | Original data access |
|---|---|---|
| **Software** | Software products | [Amazon Reviews 2023](https://amazon-reviews-2023.github.io/) |
| **Industrial** | Industrial and scientific products | [Amazon Reviews 2023](https://amazon-reviews-2023.github.io/) |
| **KuaiRec** | Short-video recommendation | [KuaiRec official repository and downloads](https://github.com/chongminggao/KuaiRec) |
| **MicroLens** | Micro-video recommendation | [MicroLens official repository and downloads](https://github.com/westlake-repl/MicroLens) |
| **DoubanBook** | Book recommendation | Obtain the original Douban book-interaction release from its dataset provider |

The supported `DS` values are **`Software`**, **`Industrial`**, **`KuaiRec`**, **`MicroLens`**, and **`DoubanBook`**. Configuration filenames use lowercase names, such as `configs/software.yaml`.

### 🧪 Demo bundles

As a courtesy to the research community, we provide a limited selection of demo data to help users explore the code and get started with reproduction. These demo bundles are shared for convenience and do not replace the original benchmark releases:

**[📥 Download Agent-R demo data from Google Drive](https://drive.google.com/drive/folders/1jvZo-w_aag9UolFQHr3U_6nLoDtu-4MW?usp=sharing)**

The demo bundles are provided as **ZIP archives**. Download the desired bundle and **unzip its contents into `data/`**. Keep the dataset directory immediately under `data/`, without an extra enclosing folder:

```text
data/
└── Software/
    ├── interaction.csv
    ├── item_profile.csv
    └── item_profile_raw.csv
```

For the Software demo bundle, extraction looks like:

```bash
mkdir -p data
unzip /path/to/Software_Demo.zip -d data
```

Extract the ZIP before running the scripts; the driver does not automatically unpack ZIP files. Demo data access is separate from downloading the original benchmark collections. Model-backed stages require the environments and hardware described below.

<details>
<summary><b>🗂️ Input schema and RecBole benchmark files</b></summary>

The pipeline expects prepared inputs:

| File | Required columns |
|---|---|
| `interaction.csv` | `userid,itemid,timestamp,label` |
| `item_profile.csv` | `itemid,item_profile` |
| `item_profile_raw.csv` | `itemid,title,brand,price,categories,description` |

User and item IDs must be consistent across files. Interaction labels are `0 = train`, `1 = validation`, and `2 = test`.

**NCL and DiffRec also require prepared RecBole benchmark files.** Before running retrieval, ensure these are present:

```text
data/recbole/Software/
├── Software.inter
├── Software.train.inter
├── Software.valid.inter
└── Software.test.inter
```

Each is tab-separated, with the header:

```text
user_id:token<TAB>item_id:token<TAB>timestamp:float
```

`<TAB>` denotes a literal tab character. The combined file contains all interactions; the split files must match the CSV labels and IDs exactly. Set `RECBOLE_DATA_PATH` to use another root containing these dataset directories.

CSV files alone do not satisfy this RecBole input requirement. The driver checks for the benchmark files before training routes. This repository consumes prepared inputs and does not include dataset preprocessing scripts.

</details>

---

<a id="setup"></a>
## ⚙️ Environment Setup

Agent-R uses separate environments for LLM workloads and RecBole to keep their dependency stacks independent. Run the following commands from the repository root.

### ① LLM environment · Python 3.11

```bash
conda create -n agentr-llm python=3.11 pip -y
conda activate agentr-llm
pip install -r requirements_llm.txt
```

The pinned stack includes PyTorch 2.7.0, Transformers 4.53.3, vLLM 0.9.2, PEFT 0.18.0, and FlashAttention 2.8.1.

### ② RecBole environment · Python 3.10

```bash
conda create -n agentr-recbole python=3.10 pip -y
conda activate agentr-recbole
pip install -r requirements_recbole.txt
```

This environment includes RecBole 1.2.1 and NumPy 1.26.4, together with the CPU-stage dependencies.

### ③ Point the scripts to both interpreters

```bash
export PY_LLM=/absolute/path/to/agentr-llm/bin/python
export PY_RECBOLE=/absolute/path/to/agentr-recbole/bin/python
export DS=Software
export NGPU=8
```

Replace the interpreter paths with your environment locations. `NGPU` is the number of GPUs used by the driver; 8 is its default, not a required method setting. The current LLM and training paths target CUDA GPUs. Install a compatible NVIDIA driver/CUDA stack for the pinned PyTorch, vLLM, and FlashAttention versions.

---

<a id="running"></a>
## 🚀 Run Agent-R

### One command · complete pipeline

After preparing the inputs and exporting the environment settings above:

```bash
bash scripts/run_pipeline.sh
```

The driver runs eight stages:

```text
1 Routes → 2 Memory → 3 Planning → 4 Candidate adaptation
        → 5 Ranking data → 6 Training → 7 Dev selection → 8 Test evaluation
```

### Stage-by-stage · reusable entry points

Use these entries to run a specific part of the workflow. All inherit `DS`, interpreter paths, GPU count, and the relevant option groups.

| Entry point | Stages | Prerequisites |
|---|---|---|
| `scripts/run_routes.sh` | **1** · retrieval and route bank | Prepared dataset and RecBole inputs |
| `scripts/run_memory.sh` | **2** · LLM user memory | Prepared dataset |
| `scripts/run_planning.sh` | **3–4** · planning and candidate adaptation | Route bank |
| `scripts/run_training.sh` | **5–6** · ranking data and training | Frozen candidates and user memory |
| `scripts/run_evaluation.sh` | **7–8** · dev selection and test evaluation | Training checkpoints and ranking data |

```bash
bash scripts/run_routes.sh
bash scripts/run_memory.sh
bash scripts/run_planning.sh
bash scripts/run_training.sh
bash scripts/run_evaluation.sh
```

Each entry runs **only its listed stages**. To run a custom contiguous range:

```bash
# Planning through candidate adaptation only.
bash scripts/run_pipeline.sh 3 4

# Resume at training and continue through test evaluation.
bash scripts/run_pipeline.sh 6
```

---

<a id="training"></a>
## 🧠 Ranking Agent Training & Evaluation

### Train bounded contextual residuals

With the route bank, frozen candidates, and LLM memory already built:

```bash
DS=Software NGPU=8 \
TRAIN_ARGS="--alpha_train 0.2 --tau 1.0 --beta 0.05 --lora_rank 16 --lr 1e-4 --epochs 2 --max_len 256" \
bash scripts/run_training.sh
```

The training entry builds ranker train/dev records and runs distributed LoRA training. Each user contributes the full candidate slate. The objective combines listwise ranking of the prior-plus-residual score with a penalty on the pre-activation residual score.

Checkpoint components are written under:

```text
pipeline/residual_ranker/checkpoints/res_<Dataset>/step_<n>/
├── adapter/       # PEFT LoRA adapter
├── head.pt        # LayerNorm and scalar scoring head
└── config.json    # Backbone, training settings, and slate size
```

Set `TAG` to change the run name consistently across training and evaluation. The repository provides training and checkpoint-loading code; it does not bundle trained agent checkpoints.

### Select on dev · pin for test

```bash
DS=Software \
EVAL_ARGS="--alpha_grid 0 0.01 0.05 0.1 0.2 0.5 --batch 128" \
bash scripts/run_evaluation.sh
```

The evaluation entry scores saved checkpoints on ranker-dev users, selects the checkpoint, prior, and positive residual weight by dev NDCG@10, and uses that fixed configuration for test evaluation. It also computes metrics over the complete frozen test population, including users whose targets were not retrieved.

The alpha grid must contain a positive value. Zero is evaluated as a prior-order consistency check and is excluded from the current final dev selection. Conditional ranking evaluation uses users whose target is in the slate; full-population evaluation includes the other users as well.

---

<a id="configuration"></a>
## 🎛️ Configuration & Hyperparameters

**Defaults are starting points, not fixed method requirements or claims of optimal settings.** In particular, the number of retained reference candidates and the complementary admission budget are independent hyperparameters.

### Shared method configuration

[`configs/method.yaml`](configs/method.yaml) controls slate size, Planner multipliers, diagnostic settings, and profile limits. By default:

```yaml
slate_size: 50
planner_down: 0.5
planner_up: 2.0
coherence_k: 10
agreement_threshold: 3
profile_top_categories: 8
profile_top_brands: 5
memory_model_tag: qwen2p5_7b_instruct
```

To use a different configuration:

```bash
export AGENTR_METHOD_CONFIG=/absolute/path/to/method.yaml
```

Use the same method configuration across stages. Keep `0 <= keep <= slate_size`; `keep + budget` need not equal the slate size. Route export/cache depths must be sufficient to fill the slate. Rebuild dependent artifacts after changing settings or inputs.

### Change experiments through environment variables

```bash
DS=Software \
EXEC_ARGS="--keep 35 --budget 15 --aux_k 100 --min_src 2 --pool_limit 160" \
AUX_ARGS="--max_history 60 --short_window 8 --stm_weight 1.0 --ltm_weight 0.7" \
bash scripts/run_pipeline.sh
```

<details>
<summary><b>🔧 Available stage option groups</b></summary>

| Variable | Configures | Representative options |
|---|---|---|
| `EXEC_ARGS` | Shared candidate executor | `--keep`, `--budget`, `--aux_k`, `--min_src`, `--pool_limit` |
| `RECBOLE_ARGS` | NCL and DiffRec | `--epochs`, `--topn`, `--extra_json` |
| `SEMANTIC_ARGS` | Semantic retrieval | `--model`, `--max_hist`, `--max_len`, `--batch`, `--topn` |
| `AUX_ARGS` | Mem-Ret and popularity retrieval | `--encoder`, `--topn`, `--max_history`, `--short_window`, `--top_categories`, `--top_brands`, `--representative_items`, `--stm_weight`, `--ltm_weight`, `--encoder_batch`, `--max_len`, `--batch_users` |
| `BANK_ARGS` | Route-bank assembly | `--depth` |
| `MEMORY_ARGS` | Memory Agent | `--llm-model-name`, `--llm-max-new-tokens`, `--llm-temperature`, `--recent-items`, `--representative-window`, `--representative-items`, `--top-categories`, `--top-brands`, `--title-repeats` |
| `PLANNER_ARGS` | Planning Agent | `--model`, `--max-new-tokens`, `--temperature`, `--max-model-len`, `--gpu-mem` |
| `SPLIT_ARGS` | Ranker train/dev split | `--train_frac` |
| `TRAIN_ARGS` | Residual ranker training | `--alpha_train`, `--tau`, `--beta`, `--lr`, `--head_lr`, `--epochs`, `--lora_rank`, `--lora_alpha`, `--lora_dropout`, `--weight_decay`, `--max_grad_norm`, `--users_per_step`, `--accum`, `--max_len`, `--seed` |
| `EVAL_ARGS` | Dev search and evaluation | `--alpha_grid`, `--priors`, `--batch` |

Stage entry points accept environment settings rather than positional arguments. Option groups are whitespace-separated. For arguments containing embedded whitespace, such as a JSON object with spaces, call the underlying Python script directly with normal shell quoting. Use individual RecBole scripts when NCL and DiffRec need separate settings.

Run a stage's Python script with `--help` for its full argument list. If you change the Memory Agent model, update `memory_model_tag` to match its generated memory filename.

</details>

---

<a id="layout"></a>
## 🗂️ Repository Map

```text
.
├── README.md
├── requirements_llm.txt
├── requirements_recbole.txt
├── configs/
│   ├── method.yaml                 # Shared method settings
│   └── <dataset>.yaml              # Five dataset / Memory Agent configurations
├── data/                           # Locally prepared inputs and downloaded demo bundles
├── scripts/
│   ├── run_pipeline.sh             # Complete pipeline or a stage range
│   ├── run_routes.sh               # Retrieval and route-bank construction
│   ├── run_memory.sh               # User memory construction
│   ├── run_planning.sh             # Planning and candidate adaptation
│   ├── run_training.sh             # Ranking data and training
│   ├── run_evaluation.sh           # Dev selection and test evaluation
│   └── build_llm_user_memory.py
├── src/
│   ├── agents/                     # Memory Agent and LLM backend
│   ├── common/                     # Configurations, schemas, and artifact paths
│   ├── data/                       # Prepared dataset loading
│   └── pipelines/                  # Recommendation metrics
└── pipeline/
    ├── route_bank/                 # Retrieval pathways and route-bank assembly
    ├── planning/                   # Calibration, diagnostics, and Planning Agent
    ├── candidate_adaptation/       # Deterministic candidate execution
    ├── residual_ranker/            # Ranking records, LoRA training, and evaluation
    ├── ranking_common/             # Shared split and evaluation helpers
    └── substrate_common/           # Frozen-slate loading
```

<a id="reproducibility"></a>
## 🔬 Reproducibility Notes

- **Keep inputs aligned.** Use consistent IDs and split labels across CSV and RecBole files. Test histories are not extended with validation interactions.
- **Run hyperparameter searches.** Treat all shipped values as starting points. Search candidate retention/admission budgets, pool settings, Planner multipliers, and ranking/training settings on validation or ranker-dev data as appropriate; do not tune on test data. Record the search space and selection criterion, and rebuild dependent artifacts when upstream settings change.
- **Record the complete configuration.** Save dataset, model identifiers, shared method YAML, stage options, GPU count, and run tag. The scripts record selected configuration metadata in generated artifacts.
- **Respect stage dependencies.** After changing candidate construction, rebuild Planner contexts/policies, frozen slates, and ranking data before training or evaluation.
- **Keep selection on dev.** Checkpoint, prior, and inference residual weight are pinned before test evaluation. The upstream evidence calibrators use validation data, including users later assigned to ranker-dev.
- **Distinguish evaluation populations.** Target-in-slate ranking metrics and complete-population recommendation metrics describe different parts of the pipeline.
- **Keep runtime files local.** Memory, route caches, slates, training records, checkpoints, and evaluation outputs are excluded by `.gitignore`. Route caches live under `outputs/route_bank/`; other stage artifacts live under their pipeline directories.

---

<a id="contact"></a>
## 💬 Questions & Communication

Questions, reproduction difficulties, and constructive feedback are welcome. Please contact the authors directly—we are happy to help investigate and resolve problems.

Whenever possible, we would appreciate a direct conversation before concerns are raised on public platforms, giving us an opportunity to clarify details and work toward a resolution. We welcome good-faith scientific discussion and reserve the right to protect our legitimate interests through appropriate legal channels in cases of false or defamatory allegations.

---

<a id="citation"></a>
## 📖 Citation

If you use Agent-R in your research, please cite:

```bibtex
@article{yang2026agentr,
  title   = {Agent-R: Making More Evidence Matter in Agentic Multi-Path Recommendation},
  author  = {Yang, Wei and Lin, Zihan and Jiang, Zhishan and Chen, Yiqun and Xia, Yu and Zhong, Rui and Mao, Jiaxin and Chen, Cheng and Ren, Huan},
  journal = {arXiv preprint},
  year    = {2026}
}
```

Please also cite the original datasets and retrieval models used in your experiments.

<div align="center">
  <br/>
  <a href="#overview">↑ Back to overview</a>
</div>
