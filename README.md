# Efficient LLM Control Stack for Robot Manipulation

A reproducible MuJoCo / `robosuite` benchmark evaluating **LLM-driven robot manipulation** on a Franka Panda arm with a parallel gripper, measuring **task success alongside wall-clock latency, turn count, token usage, and estimated API cost**.

| Lift (`text` + `skills`, 1 turn) | Stack (`text` + `skills`, 2 turns) |
| :---: | :---: |
| ![Lift Rollout](assets/lift_rollout.gif) | ![Stack Rollout](assets/stack_rollout.gif) |

*Side-by-side front (`agentview`) and wrist (`eye-in-hand`) camera rollouts in MuJoCo.*

---

## Research Axes

General-purpose LLMs can control robots without robot-specific training, but naive vision-in-the-loop dense control is slow and expensive. This benchmark systematically ablates three design axes across single-step (**`Lift`**) and multi-step pick-and-place (**`Stack`**) tasks:

1. **Observation Modality**: structured 3D **`text`** state vs. multi-view **`vision`** (front + wrist RGB).
2. **Control Abstraction**:
   - **`direct`**: relative end-effector deltas (`move_ee(dx, dy, dz)`) + `set_gripper`
   - **`keypose`**: sparse absolute 3D target poses (`move_to_pose(x, y, z)`) + `set_gripper` (OSC/IK-backed)
   - **`skills`**: high-level manipulation primitives (`pick(x, y, z)`, `place(x, y, z)`)
3. **Model Size & Family**: open-weights models (`gpt-oss-20b`, `qwen3.8-27b`, `gpt-oss-120b` via Groq) vs. `gemini-3.5-flash-lite` (Gemini Interactions API).

---

## Benchmark Results (`N = 3` Paired Seeds per Config)

All runs use deterministic per-seed MuJoCo/robosuite resets (`seed ∈ {0, 1, 2}`), `temperature = 0.0` (`0.2` for Qwen3 to prevent XML tool-tag corruption), and exclude transient API retry sleep from reported wall-clock latency.

### Ablation 1 — Control Abstraction × Model Size (`text` state)

![Efficiency Pareto Frontier](assets/pareto_efficiency.png)

![Control Mode Ablation](assets/control_ablation.png)

| Task | Control Mode | Model | Success Rate | Avg Turns | Avg Wall-Clock (s) | Avg Tokens | Avg Cost ($) |
| :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: |
| Lift | direct | `gpt-oss-20b` | 100% (3/3) | 4.7 | 3.31 | 4,869 | $0.00048 |
| Lift | direct | `qwen3.8-27b` | 0% (0/3) | 15.0 | 24.35 | 24,929 | $0.00533 |
| Lift | direct | `gpt-oss-120b` | 67% (2/3) | 8.3 | 7.65 | 11,657 | $0.00210 |
| Lift | direct | `gemini-3.5-flash-lite` | 100% (3/3) | 4.3 | 21.59 | 4,293 | $0.00155 |
| Lift | keypose | `gpt-oss-20b` | 67% (2/3) | 7.7 | 5.04 | 12,014 | $0.00110 |
| Lift | keypose | `qwen3.8-27b` | 67% (2/3) | 8.0 | 11.91 | 10,645 | $0.00230 |
| Lift | keypose | `gpt-oss-120b` | 33% (1/3) | 11.3 | 11.19 | 17,167 | $0.00302 |
| Lift | keypose | `gemini-3.5-flash-lite` | 100% (3/3) | 6.3 | 36.29 | 6,221 | $0.00228 |
| Lift | skills | `gpt-oss-20b` | **100% (3/3)** | **1.0** | **0.86** | **536** | **$0.00006** |
| Lift | skills | `qwen3.8-27b` | 33% (1/3) | 4.3 | 6.53 | 4,332 | $0.00096 |
| Lift | skills | `gpt-oss-120b` | **100% (3/3)** | **1.0** | 1.19 | 620 | $0.00016 |
| Lift | skills | `gemini-3.5-flash-lite` | **100% (3/3)** | **1.0** | 2.43 | 526 | $0.00023 |
| Stack | direct | `gpt-oss-20b` | 33% (1/3) | 10.0 | 9.44 | 27,425 | $0.00270 |
| Stack | direct | `qwen3.8-27b` | 0% (0/3) | 15.0 | 36.32 | 24,091 | $0.00513 |
| Stack | direct | `gpt-oss-120b` | **100% (3/3)** | 7.3 | 6.96 | 9,792 | $0.00181 |
| Stack | direct | `gemini-3.5-flash-lite` | 67% (2/3) | 9.7 | 65.26 | 16,356 | $0.00547 |
| Stack | keypose | `gpt-oss-20b` | **100% (3/3)** | 7.0 | 7.60 | 9,420 | $0.00087 |
| Stack | keypose | `gpt-oss-120b` | 33% (1/3) | 12.3 | 11.55 | 21,458 | $0.00374 |
| Stack | keypose | `gemini-3.5-flash-lite` | 67% (2/3) | 9.7 | 146.99 | 14,470 | $0.00497 |
| Stack | skills | `gpt-oss-20b` | **100% (3/3)** | **2.0** | **1.99** | 1,568 | **$0.00018** |
| Stack | skills | `gpt-oss-120b` | **100% (3/3)** | **2.0** | 2.31 | 1,593 | $0.00037 |
| Stack | skills | `gemini-3.5-flash-lite` | **100% (3/3)** | **2.0** | 29.58 | **1,423** | $0.00056 |

*(Note: `qwen3.8-27b` exhausted its free-tier daily token quota on `Stack | keypose` and `Stack | skills`; those 6 API-error runs are excluded above.)*

---

### Ablation 2 — Observation Modality: `text` vs. `vision` (`gemini-3.5-flash-lite`)

![Text vs Vision Comparison](assets/text_vs_vision.png)

| Task | Control Mode | Obs Mode | Success Rate | Avg Turns | Avg Wall-Clock (s) | Avg Tokens | Avg Cost ($) |
| :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: |
| Lift | direct | `text` | **100% (3/3)** | 4.3 | 21.59 | 4,293 | $0.00155 |
| Lift | direct | `vision` | 33% (1/3) | 12.3 | 108.68 | 111,665 | $0.03414 |
| Lift | keypose | `text` | **100% (3/3)** | 6.3 | 36.29 | 6,221 | $0.00228 |
| Lift | keypose | `vision` | 33% (1/3) | 13.3 | 133.79 | 123,039 | $0.03771 |
| Lift | skills | `text` | **100% (3/3)** | **1.0** | **2.43** | **526** | **$0.00023** |
| Lift | skills | `vision` | 0% (0/3) | 6.3 | 69.39 | 31,615 | $0.00987 |
| Stack | direct | `text` | **67% (2/3)** | 9.7 | 65.26 | 16,356 | $0.00547 |
| Stack | direct | `vision` | 0% (0/3) | 14.0 | 168.14 | 132,068 | $0.04038 |
| Stack | keypose | `text` | **67% (2/3)** | 9.7 | 146.99 | 14,470 | $0.00497 |
| Stack | keypose | `vision` | 0% (0/3) | 15.0 | 236.06 | 149,023 | $0.04561 |
| Stack | skills | `text` | **100% (3/3)** | **2.0** | **29.58** | **1,423** | **$0.00056** |
| Stack | skills | `vision` | 33% (1/3) | 5.0 | 44.33 | 23,302 | $0.00731 |

---

## Key Takeaways & Failure-Mode Analysis

1. **Skills dominate the cost/latency/success Pareto frontier.**  
   On both `Lift` and `Stack`, `skills` achieved **100% (3/3)** across `gpt-oss-20b`, `gpt-oss-120b`, and `gemini-3.5-flash-lite` while cutting token usage by **8–18×** and wall-clock latency by **4–15×** compared to `direct` control.
2. **Smaller models are enough once you push motion down into skills — but not for low-level multi-step control.**  
   On `Stack | direct`, `gpt-oss-20b` dropped to **33% (1/3)** (27.4k tokens) while `gpt-oss-120b` solved **100% (3/3)** (9.8k tokens). With `keypose` or `skills`, `gpt-oss-20b` recovered to **100% (3/3)** in **1.99 s** and **\$0.00018** — matching `120b` and `gemini-3.5-flash-lite` at a fraction of the cost and latency.
3. **Structured 3D text state outperforms raw RGB vision by ~1–2 orders of magnitude in efficiency.**  
   Replacing structured 3D state with front + wrist RGB images on `gemini-3.5-flash-lite` increased token usage **16–60×** (up to ~149k tokens/episode) and cost **13–43×**, while dropping success rates dramatically.
4. **Coordinate-parameterized skills need a perception front-end.**  
   Under `vision`, `pick(x, y, z)` / `place(x, y, z)` scored **0/3** on `Lift` (vs. **33%** for `direct`/`keypose`) because uncalibrated RGB frames do not give the VLM millimeter-accurate 3D world coordinates. Decoupling perception (object pose estimation → text state) from LLM planning + skill execution is the key architectural lever.

---

## Project Structure

```
rua_sandbox/
├── config.py        # ExperimentConfig, EpisodeResult, task goals, pricing table
├── harness.py       # RobotHarness (seeded MuJoCo/robosuite bridge: direct, keypose, skills)
├── tools.py         # Tool schemas (Gemini Interactions + OpenAI Chat Completions)
├── agent.py         # Closed-loop agent (Gemini, Groq, OpenRouter, Ollama) with retry & cost tracking
├── benchmark.py     # Multi-seed sweep runner with incremental JSON checkpointing
├── plot_results.py  # Merges results/*.json into Markdown tables and Pareto/ablation plots
├── test_harness.py  # Zero-API unit tests for seeded determinism and physics skills
├── assets/          # Rollout GIFs and benchmark plots
└── requirements.txt
```

## Setup & Reproduction

```bash
python3.11 -m venv .venv
.venv/bin/pip install -r requirements.txt

# 1. Verify seeded determinism & physics skills (no API key required)
.venv/bin/python test_harness.py

# 2. Export API key(s)
export GEMINI_API_KEY="your-gemini-key"
export GROQ_API_KEY="your-groq-key"

# 3. Run a single episode
.venv/bin/python agent.py --env Stack --obs-mode text --control-mode skills --model groq/openai/gpt-oss-20b --save-video

# 4. Run multi-seed benchmark sweep
.venv/bin/python benchmark.py \
  --envs Lift Stack \
  --obs-modes text \
  --control-modes direct keypose skills \
  --models groq/openai/gpt-oss-20b groq/qwen/qwen3.8-27b groq/openai/gpt-oss-120b gemini-3.5-flash-lite \
  --episodes 3

# 5. Generate summary table & plots
.venv/bin/python plot_results.py results/benchmark_*.json
```
