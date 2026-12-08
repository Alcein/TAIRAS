# SAPAIR: State-Aware Planning for LLM-Powered Multi-Turn Recommender Agents

Official implementation of **SAPAIR** (*State-Aware Planning Agent for Interactive Recommendation*), a state-conditioned procedural reuse framework for multi-turn conversational recommendation.

In multi-turn shopping dialogues, procedural applicability shifts as user feedback arrives: a workflow suited to an opening request quickly becomes stale once the user answers a clarifying question, revises a preference, or rejects a displayed item (*decision-state aliasing*). SAPAIR resolves this by coupling an explicit, executable user-state interface (**DOUS**) with dynamic, feedback-conditioned matching over reusable **Thought Patterns**.

---

## Architecture Overview

At every user-response decision boundary, SAPAIR executes a three-stage closed planning loop:

1. **Executable State Induction (DOUS & State Inducer)**
   - Maintains a canonical **Decision-Oriented User State** $s_t = (c_t, m_t, e_t)$ that decouples **seven finite, domain-invariant control axes** (*interaction phase*, *information status*, *intent stability*, *feedback type*, *explanation status*, *commitment status*, *patience risk*) from **open-vocabulary semantic memory** (active/superseded constraints, unresolved decision axes, persistent rejected items) and a **public evidence map** anchored to verbatim dialogue/catalog spans.
   - Evolves deterministically through a **ten-operator typed `StatePatch` algebra** (`initialize_state`, `set_control`, `upsert_constraint`, `supersede_constraint`, `remove_constraint`, `add_unresolved_axis`, `resolve_axis`, `record_feedback`, `terminate`, `noop`), verified by deterministic quote linking, schema validation, and transactional state reduction.
   - Powered by a compact local **State Inducer** (`Qwen3.5-4B` + LoRA) trained via **Curriculum Open-SFT** over controlled transitions, real-context shopping histories, incremental adjacent updates, and cold full-history reconstructions under evidence-first supervision.

2. **State-Conditioned Procedural Matching (SCTP)**
   - A deterministic projection maps the canonical DOUS and public-history features into a typed planner view and compositional state address.
   - The **State-Conditioned Thought Pattern (SCTP)** planner forms bounded hypotheses (comparing ask vs. recommend at turn 0; singleton view afterward), retrieves compatible **SOP** and **Insight Thought Patterns** from a versioned repository, binds their open arguments to grounded public evidence, and compiles a **legal directive frontier**.

3. **Candidate Selection & Grounded Execution (CIV & Executor)**
   - A lightweight 11-feature pairwise linear ranker, **Candidate Interaction Value (CIV)**, ranks the legal directives in the frontier.
   - A downstream LLM executor realizes the selected directive into a targeted clarifying question, catalog-grounded Top-K recommendation slate, or critique-aware repair response over the full product catalog.
   - Under the **User-Response Rematching Invariant**, every continuing user response closes the active directive, triggers a verified DOUS update, and recomputes the legal Thought Pattern frontier before the next action.

---

## Key Experimental Results

### End-to-End Multi-Turn Performance (220-Episode Primary Benchmark)

Evaluated over full Amazon product catalogs (Beauty: 91,263 items; Clothing: 94,328 items; Music: 302,803 items) across five interactive regimes (*Direct*, *Progressive*, *Ambiguous*, *Revision*, *Conflict*) using shared method-blind 5-vote consensus qrels and rubric-guided interaction evaluation:

| Group | Method | Strong@3 ↑ | Sem. NDCG@10 ↑ | Path@3 ↑ | Semantic Utility ↑ | Unnecessary ↓ |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| Retrieval | One-shot | 0.4045 | 0.2818 | 0.1273 | 0.1404 | 0.7205 |
| Retrieval | Reactive | 0.4000 | 0.2630 | 0.1682 | 0.1176 | 0.5750 |
| General Agent | Tool Agent | 0.7409 | 0.5352 | 0.5455 | 0.5519 | 0.2114 |
| General Agent | ReAct | 0.7682 | 0.5552 | 0.6136 | 0.5888 | 0.1875 |
| Elicitation | Ask-then-Recommend | 0.7682 | 0.5662 | 0.4318 | 0.5986 | 0.2386 |
| Adapted CRS | Item-Centered | 0.8136 | 0.6043 | 0.5545 | 0.6509 | 0.1727 |
| Adapted CRS | ChatCRS | 0.7545 | 0.5439 | 0.5727 | 0.5721 | 0.2034 |
| Adapted Agent | RecMind | 0.7636 | 0.5838 | 0.5045 | 0.5635 | 0.2489 |
| Experience-based | TAIRA | 0.7909 | 0.6261 | 0.3091 | 0.5499 | 0.4091 |
| **Proposed** | **SAPAIR** | **0.8591** | **0.6896** | **0.7818** | **0.7407** | **0.0534** |
| *Gain over best baseline* | | *+5.59%* | *+10.14%* | *+27.41%* | *+13.80%* | *-69.08%* |

### Controlled Architectural Ablations (60-Episode Balanced Subset)

| Configuration | Strong@3 ↑ | Sem. NDCG@10 ↑ | Path@3 ↑ | Semantic Utility ↑ | Unnecessary ↓ |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Full SAPAIR** | **0.9333** | **0.7370** | **0.9000** | **0.8233** | **0.0167** |
| Frozen-state | 0.7667 | 0.5417 | 0.7333 | 0.4597 | 0.1045 |
| Frozen-Pattern | 0.7000 | 0.5650 | 0.6667 | 0.3992 | 0.1086 |
| No-Pattern free planning | 0.8500 | 0.6188 | 0.7667 | 0.7145 | 0.0875 |
| SOP-first selector (w/o CIV) | 0.8667 | 0.7153 | 0.8333 | 0.7543 | 0.0250 |

### State Inducer Quality, OOD Transfer, and Local Efficiency

- **Held-out in-domain state induction (104 views):** Curriculum Open-SFT improves Relaxed Constraint F1 from `0.3438` to `0.7219`, Status-aware Constraint F1 from `0.0873` to `0.4821`, Control Accuracy from `0.6058` to `0.7168`, and Action-Signature Agreement from `0.3942` to `0.5673` (`0.7143` on incremental updates) at a `0.9327` reducer pass rate.
- **Zero-shot cross-domain transfer (MG-ShopDial, 200 prefixes across 4 unseen categories):** Retains `0.8100` executable pass rate, `0.7900` Rejected F1, and `0.7800` conflict-free rate without domain adaptation.
- **Local 4B Inducer vs. Hosted LLM Inducer (60 episodes):** Replacing a hosted LLM inducer (`GPT-5.6-Luna`) with the local 4B Open-SFT inducer improves every downstream metric (Evidence@1/3/10: `0.4833 / 0.5667 / 0.7500` vs. `0.4167 / 0.5167 / 0.7000`; Evidence-Path@3: `0.5333` vs. `0.4833`; Utility: `0.6400` vs. `0.5857`), while eliminating all 111 external API calls (`252,328` → `0` hosted tokens) and reducing per-decision token usage by **3.1×** (`2,336` → `754`).

---

## Repository Structure

```text
├── configs/
│   ├── civ_ranker.joblib              # Fitted 11-feature pairwise CIV preference ranker
│   ├── compiler_local.json            # Local Qwen3.5-4B LoRA State Inducer runtime profile
│   └── train_sft.json                 # Curriculum Open-SFT training configuration
├── data/
│   ├── benchmark/                     # 300 controlled multi-turn episodes, allocation manifest, dev trajectories
│   ├── catalogs/                      # Full Amazon Beauty, Clothing, and Music product catalogs
│   └── sft/                           # Curriculum Open-SFT splits (1,064 train / 103 dev / 104 test)
├── src/taira_mt/
│   ├── state_compiler/                # DOUS schema, quote linker, verifier, reducer, and local inference
│   ├── state_training/                # Multi-view dataset assembly, Curriculum Open-SFT, and held-out evaluation
│   ├── mt_agent/                      # Thought Patterns, SCTP, CIV, executors, ablations, and baselines
│   ├── multiturn_benchmark/           # Controlled benchmark construction and hybrid user simulator
│   └── cli/                           # Command-line entry points for indexing, rollout, training, and evaluation
└── tests/                             # Unit tests for schema/reducer contracts and catalog retrieval
```

> **Note on naming:** Internal Python package and CLI identifiers (e.g., `taira_mt`, `dsus`, `taira-mt-compiler`) are retained for code and checkpoint compatibility.

---

## Installation & Quick Verification

Requires **Python 3.10–3.12**. From the repository root:

```bash
python -m pip install -e '.[ml,llm,dev]'
python -m pytest -q tests
```

Build the reusable full-catalog retrieval indexes (one-time setup) and run a quick offline verification episode without external API calls:

```bash
python -m taira_mt.cli.build_mt_catalog_index
python -m taira_mt.cli.run_mt_baseline \
  --policy taira-mt-rule --max-cases 1 --maximum-turns 2
```

Generated retrieval indexes and rollout artifacts are saved under `artifacts/`.

---

## Running SAPAIR, Baselines, and Ablations

### Full SAPAIR Agent

Install the local model dependencies, place the trained Open-SFT LoRA adapter in `models/dous-open-sft/`, and configure your OpenAI-compatible LLM executor via environment variables:

```bash
python -m pip install -e '.[state-compiler-train]'

export TAIRA_MT_API_KEY='your-api-key'
export TAIRA_MT_BASE_URL='https://your-provider.example/v1'
export SAPAIR_EXECUTOR_MODEL='your-executor-model'

python -m taira_mt.cli.run_mt_baseline \
  --policy taira-mt-compiler \
  --state-compiler-profile configs/compiler_local.json \
  --civ-model configs/civ_ranker.joblib \
  --selector-mode learned \
  --model "$SAPAIR_EXECUTOR_MODEL" \
  --provider-profile-id user-configured \
  --max-completion-tokens 4096 \
  --max-cases 1 --maximum-turns 2
```

### Supported Baselines and Ablations

Pass `--policy` to `taira_mt.cli.run_mt_baseline` to run any evaluated baseline:

| Paper Method | `--policy` Flag |
| :--- | :--- |
| One-shot Retrieval / Reactive Retrieval | `one-shot` / `reactive` |
| Unstructured Tool Agent / ReAct / Ask-then-Recommend | `unstructured-tool-llm` / `react-llm` / `ask-first-llm` |
| Item-Centered / ChatCRS / RecMind | `item-centered-llm` / `chatcrs-llm` / `recmind-llm` |
| TAIRA | `legacy-taira-llm` |
| **SAPAIR** | `taira-mt-compiler` |

Controlled ablations use the same `taira-mt-compiler` command with the following flags:

- **Frozen-state:** `--dsus-mode opening-frozen`
- **Frozen-Pattern:** `--pattern-mode opening-frozen`
- **No-Pattern free planning:** `--pattern-mode none-state-direct`
- **SOP-first (w/o CIV):** `--selector-mode sop-first`

---

## Training

### 1. State Inducer (Curriculum Open-SFT)

`configs/train_sft.json` configures two epochs of rank-32 LoRA fine-tuning (`Qwen/Qwen3.5-4B`, learning rate `1e-5`, sequence length `4096`, `bf16`) over `data/sft/train.jsonl` (1,064 records: 220 adjacent updates, 631 cold reconstructions, and 213 controlled rehearsal transitions). Place the opening-initialized adapter in `models/opening-calibrated/` (or set `initial_adapter_path` in `configs/train_sft.json`) and run:

```bash
python -m pip install -e '.[state-compiler-train]'
python -m taira_mt.cli.train_dsus_state_compiler_sft \
  --config configs/train_sft.json
```

The resulting adapter is written to `models/dous-open-sft/`. Relative paths inside config files are resolved relative to `configs/`.

### 2. Candidate Interaction Value (CIV) Ranker

To refit the pairwise linear CIV ranker from development trajectories (`data/benchmark/development_trajectories.jsonl`):

```bash
python -m taira_mt.cli.train_mt_civ
```

---

## Benchmark & Data

- **Catalogs (`data/catalogs/`):** Full Amazon product metadata for Beauty (`91,263` items), Clothing (`94,328` items), and Music (`302,803` items), paired with complex single-turn shopping queries.
- **Controlled Multi-Turn Benchmark (`data/benchmark/`):** 300 catalog-grounded multi-turn episodes balanced across the three domains and five interaction regimes (20 development calibration episodes, 220 primary evaluation episodes, and a nested balanced 60-episode ablation subset). During rollout, evaluated agents observe only the opening request, subsequent public user turns, their own actions, and catalog tool outputs.
- **Data Terms:** Product catalogs originate from Amazon e-commerce datasets, and state-induction splits include synthetic supervision and samples derived from external dialogues; downstream use is subject to the respective upstream data licenses.
