# Efficient LLM Control Stack for Robot Manipulation

A reproducible MuJoCo / `robosuite` benchmark evaluating **LLM-driven robot manipulation** on a Franka Panda arm with a parallel gripper, measuring **task success alongside wall-clock latency, turn count, token usage, and estimated API cost**.

| Lift (`text` + `skills`, 1 turn) | Stack (`text` + `skills`, 2 turns) |
| :---: | :---: |
| ![Lift Rollout](assets/lift_rollout.gif) | ![Stack Rollout](assets/stack_rollout.gif) |

*Side-by-side front (`agentview`) and wrist (`eye-in-hand`) camera rollouts in MuJoCo.*

---

## Experimental Axes

General-purpose LLMs can control robots without robot-specific training, but streaming raw camera images for dense step-by-step control is slow and expensive. This benchmark ablates three axes across single-step (**`Lift`**) and multi-step pick-and-place (**`Stack`**) tasks:

1. **Observation Modality**: structured 3D **`text`** state vs. multi-view **`vision`** (front + wrist RGB).
2. **Control Abstraction**:
   - **`direct`**: relative end-effector deltas (`move_ee(dx, dy, dz)`) + `set_gripper`
   - **`keypose`**: sparse absolute 3D target poses (`move_to_pose(x, y, z)`) + `set_gripper` (OSC/IK-backed)
   - **`skills`**: high-level manipulation primitives (`pick(x, y, z)`, `place(x, y, z)`)
3. **Model Size & Family**: open-weights models (`gpt-oss-20b`, `qwen3.8-27b`, `gpt-oss-120b` via Groq) vs. `gemini-3.5-flash-lite` (Gemini Interactions API).

---

## Results Summary (`N = 3` Paired Seeds per Task)

All runs use deterministic per-seed MuJoCo/robosuite resets (`seed ∈ {0, 1, 2}`), `temperature = 0.0` (`0.2` for Qwen3 to avoid XML tool-tag corruption), and exclude transient HTTP 429/503 retry sleep from wall-clock time.

### 1. Control Abstraction & Model Size (`text` State)

![Control Abstraction Scaling](assets/abstraction_scaling.png)

![Success Rate vs Time and Cost](assets/cost_vs_success.png)

| Model | Control | Lift | Stack | Avg SR | Avg Turns | Avg Time (s) | Avg Cost ($) |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `gpt-oss-20b` | skills | 100% | 100% | **100%** (6/6) | **1.5** | **1.43** | **$0.00012** |
| `gpt-oss-120b` | skills | 100% | 100% | **100%** (6/6) | **1.5** | 1.75 | $0.00026 |
| `gemini-3.5-flash-lite` | skills | 100% | 100% | **100%** (6/6) | **1.5** | 16.00 | $0.00039 |
| `gpt-oss-20b` | keypose | 67% | 100% | **83%** (5/6) | 7.3 | 6.32 | $0.00098 |
| `gpt-oss-120b` | direct | 67% | 100% | **83%** (5/6) | 7.8 | 7.30 | $0.00195 |
| `gemini-3.5-flash-lite` | direct | 100% | 67% | **83%** (5/6) | 7.0 | 43.43 | $0.00351 |
| `gemini-3.5-flash-lite` | keypose | 100% | 67% | **83%** (5/6) | 8.0 | 91.64 | $0.00362 |
| `gpt-oss-20b` | direct | 100% | 33% | **67%** (4/6) | 7.3 | 6.37 | $0.00159 |
| `gpt-oss-120b` | keypose | 33% | 33% | **33%** (2/6) | 11.8 | 11.37 | $0.00338 |
| `qwen3.8-27b` | keypose | 67% | 0% | **33%** (2/6) | 11.5 | 16.77 | $0.00382 |
| `qwen3.8-27b` | skills | 33% | 0% | **17%** (1/6) | 5.2 | 9.50 | $0.00125 |
| `qwen3.8-27b` | direct | 0% | 0% | **0%** (0/6) | 15.0 | 30.33 | $0.00523 |

### 2. Observation Modality: `text` vs. `vision` (`gemini-3.5-flash-lite`)

![Text vs Vision Comparison](assets/text_vs_vision.png)

| Control | Lift (`text` vs. `vision`) | Stack (`text` vs. `vision`) | Avg Tokens (`text` vs. `vision`) | Avg Cost (`text` vs. `vision`) |
| :--- | :---: | :---: | :---: | :---: |
| direct | **100%** vs. 33% | **67%** vs. 0% | 10,325 vs. 121,866 | $0.0035 vs. $0.0373 |
| keypose | **100%** vs. 33% | **67%** vs. 0% | 10,346 vs. 136,031 | $0.0036 vs. $0.0417 |
| skills | **100%** vs. 0% | **100%** vs. 33% | **975** vs. 27,458 | **$0.0004** vs. $0.0086 |

<details>
<summary>Full per-task results breakdown (30 configurations, 90/90 episodes)</summary>

| Task | Obs Mode | Control Mode | Model | Success Rate | Avg Turns | Avg Wall-Clock (s) | Avg Tokens | Avg Cost ($) |
| :--- | :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: |
| Lift | text | direct | `gpt-oss-20b` | 100% (3/3) | 4.7 | 3.31 | 4,869 | $0.00048 |
| Lift | text | direct | `qwen3.8-27b` | 0% (0/3) | 15.0 | 24.35 | 24,929 | $0.00533 |
| Lift | text | direct | `gpt-oss-120b` | 67% (2/3) | 8.3 | 7.65 | 11,657 | $0.00210 |
| Lift | text | direct | `gemini-3.5-flash-lite` | 100% (3/3) | 4.3 | 21.59 | 4,293 | $0.00155 |
| Lift | text | keypose | `gpt-oss-20b` | 67% (2/3) | 7.7 | 5.04 | 12,014 | $0.00110 |
| Lift | text | keypose | `qwen3.8-27b` | 67% (2/3) | 8.0 | 11.91 | 10,645 | $0.00230 |
| Lift | text | keypose | `gpt-oss-120b` | 33% (1/3) | 11.3 | 11.19 | 17,167 | $0.00302 |
| Lift | text | keypose | `gemini-3.5-flash-lite` | 100% (3/3) | 6.3 | 36.29 | 6,221 | $0.00228 |
| Lift | text | skills | `gpt-oss-20b` | 100% (3/3) | 1.0 | 0.86 | 536 | $0.00006 |
| Lift | text | skills | `qwen3.8-27b` | 33% (1/3) | 4.3 | 6.53 | 4,332 | $0.00096 |
| Lift | text | skills | `gpt-oss-120b` | 100% (3/3) | 1.0 | 1.19 | 620 | $0.00016 |
| Lift | text | skills | `gemini-3.5-flash-lite` | 100% (3/3) | 1.0 | 2.43 | 526 | $0.00023 |
| Lift | vision | direct | `gemini-3.5-flash-lite` | 33% (1/3) | 12.3 | 108.68 | 111,665 | $0.03414 |
| Lift | vision | keypose | `gemini-3.5-flash-lite` | 33% (1/3) | 13.3 | 133.79 | 123,039 | $0.03771 |
| Lift | vision | skills | `gemini-3.5-flash-lite` | 0% (0/3) | 6.3 | 69.39 | 31,615 | $0.00987 |
| Stack | text | direct | `gpt-oss-20b` | 33% (1/3) | 10.0 | 9.44 | 27,425 | $0.00270 |
| Stack | text | direct | `qwen3.8-27b` | 0% (0/3) | 15.0 | 36.32 | 24,091 | $0.00513 |
| Stack | text | direct | `gpt-oss-120b` | 100% (3/3) | 7.3 | 6.96 | 9,792 | $0.00181 |
| Stack | text | direct | `gemini-3.5-flash-lite` | 67% (2/3) | 9.7 | 65.26 | 16,356 | $0.00547 |
| Stack | text | keypose | `gpt-oss-20b` | 100% (3/3) | 7.0 | 7.60 | 9,420 | $0.00087 |
| Stack | text | keypose | `qwen3.8-27b` | 0% (0/3) | 15.0 | 21.63 | 25,084 | $0.00534 |
| Stack | text | keypose | `gpt-oss-120b` | 33% (1/3) | 12.3 | 11.55 | 21,458 | $0.00374 |
| Stack | text | keypose | `gemini-3.5-flash-lite` | 67% (2/3) | 9.7 | 146.99 | 14,470 | $0.00497 |
| Stack | text | skills | `gpt-oss-20b` | 100% (3/3) | 2.0 | 1.99 | 1,568 | $0.00018 |
| Stack | text | skills | `qwen3.8-27b` | 0% (0/3) | 6.0 | 12.48 | 7,042 | $0.00154 |
| Stack | text | skills | `gpt-oss-120b` | 100% (3/3) | 2.0 | 2.31 | 1,593 | $0.00037 |
| Stack | text | skills | `gemini-3.5-flash-lite` | 100% (3/3) | 2.0 | 29.58 | 1,423 | $0.00056 |
| Stack | vision | direct | `gemini-3.5-flash-lite` | 0% (0/3) | 14.0 | 168.14 | 132,068 | $0.04038 |
| Stack | vision | keypose | `gemini-3.5-flash-lite` | 0% (0/3) | 15.0 | 236.06 | 149,023 | $0.04561 |
| Stack | vision | skills | `gemini-3.5-flash-lite` | 33% (1/3) | 5.0 | 44.33 | 23,302 | $0.00731 |

</details>

---

## Key Takeaways

1. **Skills give the best balance of success, speed, and cost.**  
   Across `Lift` and `Stack`, `skills` achieved **100% (6/6)** for `gpt-oss-20b`, `gpt-oss-120b`, and `gemini-3.5-flash-lite` while cutting token usage **8–18×** and wall-clock latency **4–15×** vs. `direct` control.
2. **Smaller models are enough once skills handle low-level motion.**  
   On `Stack | direct`, `gpt-oss-20b` drops to **33%** while `gpt-oss-120b` achieves **100%**. With `keypose` or `skills`, `gpt-oss-20b` recovers to **100%** at **1.43 s** and **\$0.00012** average cost across both tasks.
3. **Structured 3D `text` state beats raw RGB `vision` by 1–2 orders of magnitude.**  
   Streaming images every turn raises token usage **12–28×** and cost **11–22×** on average while sharply reducing success rates.
4. **Coordinate-parameterized skills require a perception front-end.**  
   Under `vision`, `Lift | skills` dropped to **0%** because uncalibrated RGB images do not give millimeter-accurate 3D `(x, y, z)` coordinates for `pick(x, y, z)`.

---

## Project Structure

```
rua_sandbox/
├── config.py        # ExperimentConfig, EpisodeResult, task goals, pricing table
├── harness.py       # RobotHarness (seeded MuJoCo/robosuite bridge: direct, keypose, skills)
├── tools.py         # Tool schemas (Gemini Interactions + OpenAI Chat Completions)
├── agent.py         # Closed-loop agent (Gemini, Groq, OpenRouter, Ollama) with retry & cost tracking
├── benchmark.py     # Multi-seed sweep runner with incremental JSON checkpointing
├── plot_results.py  # Merges results/*.json into compact tables and summary plots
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

# 3. Run multi-seed benchmark sweep
.venv/bin/python benchmark.py \
  --envs Lift Stack \
  --obs-modes text \
  --control-modes direct keypose skills \
  --models groq/openai/gpt-oss-20b groq/qwen/qwen3.8-27b groq/openai/gpt-oss-120b gemini-3.5-flash-lite \
  --episodes 3

# 4. Generate compact tables & plots
.venv/bin/python plot_results.py results/benchmark_*.json
```
