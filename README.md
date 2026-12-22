# Multi-Architecture & Multimodal LLM Control Benchmark

A reproducible MuJoCo / `robosuite` benchmark evaluating **open-weights LLMs and VLMs** on Franka Panda manipulation tasks. By self-hosting matched-VRAM architectures (~16–18 GB Q4) on the exact same **NVIDIA L4 (24 GB)** via `llama-server` (with CPU `osmesa` rendering), this benchmark isolates pure model behavior and measures **success rate alongside turns, LLM latency, decode throughput (`tok/s`), token usage, and peak VRAM**.

| Lift (`text` + `skills`, 1 turn) | Stack (`text` + `skills`, 2 turns) |
| :---: | :---: |
| ![Lift Rollout](assets/lift_rollout.gif) | ![Stack Rollout](assets/stack_rollout.gif) |

*Side-by-side front (`agentview`) and wrist (`eye-in-hand`) camera rollouts in MuJoCo.*

---

## Benchmark Design

All runs use deterministic per-seed MuJoCo resets and `temperature = 0.0` across four controlled dimensions (**201 clean non-error L4 episodes total**):

- **Tasks:** `Lift` (single-step cube grasp), `Stack` (two-cube stacking), and `PickPlaceCan` (wide-workspace can grasp and bin placement). A 4-DOF `NutAssemblyRound` environment is also included and oracle-verified.
- **Observation Modes:**
  - `text`: oracle 3D object coordinates + robot proprioception.
  - `vision`: front + wrist RGB images + proprioception (no 3D object coordinates).
  - `vision_tools`: front + wrist RGB + proprioception + a calibrated MuJoCo RGB-D + segmentation tool, `get_object_position(object_name)` (2.2–6.8 mm 3D localization accuracy).
- **Control Abstractions:** `direct` (`move_ee`), `keypose` (`move_to_pose`), and `skills` (`pick`, `place`).
- **Self-Hosted Architectures (NVIDIA L4, Q4):**
  - **Dense:** `Qwen3.8-27B` (27.8B active, 3:1 Gated DeltaNet + attention, multimodal, `native` tool calls)
  - **Sparse MoE:** `Gemma-4-26B-A4B` (25.2B / 3.8B active, multimodal, `native` tool calls)
  - **Looped Sparse MoE:** `Inkling-2-Mini` (26.4B / 3.4B active, middle 12 layers looped 3×, multimodal, single-tool `json` mode)
  - **Hybrid SSM + MoE:** `Nemotron-3-Nano-30B-A3B` (31.6B / 3.2B active, Mamba-2 + MoE, text-only, `native` tool calls)

---

## Experiment 1: Architecture Scaling Across Control Levels (`text`, 72 Runs)

Evaluates all four architectures on `Lift` and `Stack` across `direct`, `keypose`, and `skills` (`N = 3` paired seeds, 15-turn cap, `--no-mmproj`). Note: `Qwen3.8` and `Nemotron` ran non-thinking while `Inkling` and `Gemma-4` ran with default thinking enabled; Experiment 2 removes this asymmetry.

| Model | Architecture | Overall SR | Avg Turns | Avg LLM (s) | Decode (`tok/s`) | Avg Out Tok | Peak VRAM (MB) |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `Inkling-2-Mini` | Looped Sparse MoE | **100.0%** (18/18) | **4.78** | 40.06 | 39.7 | 1,630 | 16,528 |
| `Qwen3.8-27B` | Dense (DeltaNet) | **94.4%** (17/18) | 5.78 | 23.93 | 13.2 | **318** | **16,196** |
| `Gemma-4-26B-A4B` | Sparse MoE | 72.2% (13/18) | 6.78 | 61.60 | 51.8 | 3,245 | 17,242 |
| `Nemotron-3-Nano` | Hybrid SSM + MoE | 44.4% (8/18) | 9.17 | **7.16** | **67.5** | 496 | 17,714 |

![Control Abstraction Scaling on L4](assets/l4/abstraction_scaling.png)

![Success Rate vs Tokens and Latency on L4](assets/l4/latency_vs_success.png)

- **Skills equalize accuracy and expose hardware speed:** All four models reach **100% (6/6)** on `skills`, with `Nemotron-3-Nano` averaging **1.27 s** LLM latency (`0.87 s` on `Lift`, `1.67 s` on `Stack`)—over 5× faster than dense `Qwen3.8-27B` (`6.95 s`).
- **Decode speed scales inversely with active parameters:** `Qwen3.8` (`13.2 tok/s`) < `Inkling` (`39.7 tok/s`) < `Gemma-4` (`51.8 tok/s`) < `Nemotron` (`67.5 tok/s`).
- **Low-level control separates architectures:** Only `Inkling-2-Mini` reached **100% (18/18)** including `Stack | direct`. Self-hosting `Qwen3.8-27B` also lifted `Stack | keypose` from **33%** (earlier Groq API run) to **100%**, confirming the earlier drop was a remote tool-parser bug.

---

## Experiment 2: Multimodal Thinking-ON Benchmark (129 Runs)

Evaluates the three multimodal models with **Thinking ON** and vision projectors loaded on L4 across `Stack` and `PickPlaceCan`:
- **Core sweep (`N = 5`, 120 runs):** `text` vs. `vision_tools`, `keypose` + `skills`, 14-turn cap, 2,048 max tokens.
- **Raw `vision` baseline (`N = 3`, 9 runs):** `Stack | skills`, 6-turn cap, 1,024 max tokens.

### Overall Core Summary (40 Episodes per Model)

| Model (Thinking ON) | Architecture | Overall SR | Avg Turns | Avg LLM (s) | Decode (`tok/s`) | Avg In / Out Tok | Peak VRAM (MB) |
| :--- | :--- | ---: | ---: | ---: | ---: | :---: | ---: |
| `Inkling-2-Mini` | Looped Sparse MoE | **87.5%** (35/40) | 6.90 | 54.8 | 38.5 | 13,094 / 2,140 | **17,298** |
| `Qwen3.8-27B` | Dense (DeltaNet) | **87.5%** (35/40) | **6.78** | 131.5 | 14.4 | 13,851 / **1,886** | 17,408 |
| `Gemma-4-26B-A4B` | Sparse MoE | 75.0% (30/40) | 7.28 | **48.2** | **50.5** | **10,936** / 2,445 | 18,558 |

### Modality × Control Breakdown (`Stack` + `PickPlaceCan`)

| Obs Mode | Control | Model | Success Rate | Avg Turns | Perc Calls | Avg LLM (s) | Avg Total Tok |
| :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: |
| `vision` *(Stack)* | `skills` | `Qwen3.8-27B` | **0%** (0/3) | 1.0 | 0.0 | 69.7 | 2,009 |
| `vision` *(Stack)* | `skills` | `Inkling-2-Mini` | **0%** (0/3) | 6.0 | 0.0 | 146.2 | 12,978 |
| `vision` *(Stack)* | `skills` | `Gemma-4-26B-A4B` | **0%** (0/3) | 3.0 | 0.0 | 38.7 | 4,704 |
| `vision_tools` | `skills` | `Qwen3.8-27B` | **100%** (10/10) | **3.3** | **2.1** | 91.1 | **6,244** |
| `vision_tools` | `skills` | `Inkling-2-Mini` | **100%** (10/10) | 4.5 | 2.3 | 35.1 | 8,599 |
| `vision_tools` | `skills` | `Gemma-4-26B-A4B` | 90% (9/10) | 5.0 | 2.3 | **34.4** | 8,227 |
| `text` *(oracle)* | `skills` | `Qwen3.8-27B` | **100%** (10/10) | **2.0** | 0.0 | 56.3 | 2,860 |
| `text` *(oracle)* | `skills` | `Inkling-2-Mini` | **100%** (10/10) | **2.0** | 0.0 | 36.8 | 3,763 |
| `text` *(oracle)* | `skills` | `Gemma-4-26B-A4B` | **100%** (10/10) | **2.0** | 0.0 | **17.1** | **2,367** |
| `vision_tools` | `keypose` | `Qwen3.8-27B` | **90%** (9/10) | **10.5** | 2.2 | 185.6 | 30,181 |
| `vision_tools` | `keypose` | `Gemma-4-26B-A4B` | 60% (6/10) | **10.5** | **2.1** | **70.6** | **22,475** |
| `vision_tools` | `keypose` | `Inkling-2-Mini` | 50% (5/10) | 12.0 | 2.8 | 91.6 | 31,706 |
| `text` *(oracle)* | `keypose` | `Inkling-2-Mini` | **100%** (10/10) | **9.1** | 0.0 | **55.6** | **16,871** |
| `text` *(oracle)* | `keypose` | `Qwen3.8-27B` | 60% (6/10) | 11.3 | 0.0 | 192.9 | 23,664 |
| `text` *(oracle)* | `keypose` | `Gemma-4-26B-A4B` | 50% (5/10) | 11.6 | 0.0 | 70.6 | 20,454 |

![Modality Comparison and Latency Pareto on L4](assets/l4_v2/modality_comparison.png)

![Thinking-ON Text Pareto on L4](assets/l4_v2/latency_vs_success.png)

### Key Takeaways

1. **Calibrated 3D perception resolves raw vision failure at a clear turn/token cost:** Raw RGB `vision` scores **0% (0/9)** across all three VLMs. Adding calibrated RGB-D `get_object_position()` lifts `skills` success from **0% → 97% (29/30)**, while adding **+1.3 to +3.0 turns**, **+2.1–2.3 perception calls**, and **2.2–3.5× total tokens** relative to oracle `text`.
2. **Looped MoE matches Dense accuracy at 2.4× lower latency:** `Inkling-2-Mini` ties `Qwen3.8-27B` at **87.5% (35/40)** overall (`54.8 s` vs. `131.5 s`) and reaches **100% (10/10)** on `text | keypose`.
3. **Visual feedback and parallel tool calling favor `Qwen3.8-27B` under `vision_tools` (95% = 19/20):** Its `keypose` SR rose from **60% (`text`) → 90% (`vision_tools`)**, and parallel tool calls saved 1–2 turns over `Inkling-2-Mini`'s single-tool JSON mode (which caused all 5 of `Inkling`'s failures on `Stack | vision_tools | keypose` by hitting the 14-turn cap).
4. **Unconstrained thinking can hurt simple waypoint planning:** Enabling Thinking ON dropped `Qwen3.8-27B` on `Stack | text | keypose` from **100% (3/3, 7.0 turns, 28.1 s, 371 out-tok)** in Experiment 1 to **40% (2/5, 13.0 turns, 262.4 s, 3,810 out-tok)** in Experiment 2.

---

<details>
<summary>Earlier Cloud-API Baseline (Groq + Gemini, <code>Lift</code> + <code>Stack</code>, 90/90 Runs)</summary>

Before self-hosting on L4, we benchmarked `gpt-oss-20b`, `qwen3.8-27b`, `gpt-oss-120b` (Groq) and `gemini-3.5-flash-lite` (Gemini API) on `Lift` + `Stack` (`N = 3`).

![API Control Abstraction Scaling](assets/abstraction_scaling.png)

![API Success Rate vs Tokens and Cost](assets/cost_vs_success.png)

![API Text vs Vision](assets/text_vs_vision.png)

- On `text | skills`, all four API models reached **100% (6/6)** in 1.5 avg turns (`$0.00012–$0.00039`/ep), cutting tokens 10–15× vs. `direct`.
- On `gemini-3.5-flash-lite`, raw `vision` increased tokens 12–28× and cost 11–22× while dropping `Stack` SR to 0–33%.
- Groq's native XML tool parser stripped minus signs on `qwen/qwen3.8-27b`; switching to JSON mode restored `skills` to 100%, and self-hosting on L4 later restored `Stack | keypose` from 33% to 100%.

</details>

---

## Repository Structure

```
rua_sandbox/
├── config.py                # ExperimentConfig, EpisodeResult, local L4 model presets, task goals
├── harness.py               # RobotHarness (seeded MuJoCo/robosuite bridge, 4-DOF yaw, RGB-D perception)
├── tools.py                 # Tool schemas (direct, keypose, skills, get_object_position)
├── agent.py                 # Closed-loop agent (local llama-server, vLLM, HF, Gemini, Groq, OpenRouter)
├── benchmark.py             # Multi-seed sweep runner with incremental JSON checkpointing
├── serve_local.py           # llama-server lifecycle manager & preset registry
├── run_l4_sweep.py          # Sequential single-GPU sweep runner (loads/unloads one model at a time)
├── plot_results.py          # Aggregates results/*.json into compact tables and PNG figures
├── test_harness.py          # Zero-API unit tests (determinism, physics skills, RGB-D, JSON parsing)
├── colab_l4_benchmark.ipynb # End-to-end Google Colab L4 notebook
└── assets/                  # Rollout GIFs and benchmark plots
```

## Setup & Reproduction

```bash
python3.11 -m venv .venv
.venv/bin/pip install -r requirements.txt

# 1. Verify deterministic physics, RGB-D projection, and tool parsing (no GPU/API needed)
MUJOCO_GL=osmesa .venv/bin/python test_harness.py

# 2. Run the multimodal L4 sweep (see colab_l4_benchmark.ipynb for Colab setup)
MUJOCO_GL=osmesa python3 run_l4_sweep.py \
  --llama-server-bin /content/llama.cpp/build/bin/llama-server \
  --port 18080 \
  --presets dense-qwen3.8-27b moe-gemma4-26b-a4b looped-inkling2-mini \
  --envs Stack PickPlaceCan \
  --obs-modes text vision_tools \
  --control-modes keypose skills \
  --episodes 5 \
  --max-turns 14 \
  --max-tokens 2048 \
  --output results/l4_v2_clean.json

# 3. Generate tables and plots
python3 plot_results.py results/l4_v2_clean.json results/l4_v2_raw_vision.json --out-dir assets/l4_v2
```
