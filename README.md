# Multi-Architecture & Multimodal LLM Control Benchmark

A reproducible MuJoCo / `robosuite` benchmark for evaluating **open-weights LLMs and VLMs** on Franka Panda robot manipulation. All models are self-hosted on the exact same **NVIDIA L4 (24 GB)** via `llama-server` with CPU `osmesa` rendering, removing cloud-provider noise and measuring **task success alongside turns, latency, decode speed, token usage, and GPU memory**.

| Stack (`skills`, 2 turns) | PickPlaceCan (`skills`, 2 turns) |
| :---: | :---: |
| ![Stack Rollout](assets/stack_rollout.gif) | ![PickPlaceCan Rollout](assets/pickplace_can_rollout.gif) |

*Side-by-side front (`agentview`) and wrist (`eye-in-hand`) camera rollouts in MuJoCo.*

---

## Benchmark Setup

Every configuration runs with deterministic per-seed MuJoCo resets and `temperature = 0.0`, totaling **321 unique, zero-error L4 episodes** across three stages (72 in Experiment 1, 129 in Experiment 2, and 120 new episodes in Experiment 3 that pair with Experiment 2's 120 Thinking-ON episodes):

- **Tasks:** `Lift` (single-step cube grasp), `Stack` (two-cube stacking), and `PickPlaceCan` (wide-workspace grasp and bin placement). A 4-DOF `NutAssemblyRound` task is also included and oracle-verified.
- **Observation Modes:**
  - `text` — oracle 3D object coordinates and robot proprioception.
  - `vision` — front and wrist RGB cameras plus proprioception, with no 3D object coordinates.
  - `vision_tools` — RGB cameras and proprioception plus a calibrated RGB-D localization tool (`get_object_position`), verified to within 2–7 mm in simulation.
- **Control Levels:** `direct` (relative deltas), `keypose` (sparse 3D waypoints), and `skills` (high-level `pick` and `place` primitives).
- **Self-Hosted Models (matched ~16–18 GB Q4 footprint on L4):**
  - `Qwen3.8-27B` — Dense (27.8B active, Gated DeltaNet + attention, multimodal, native tool calls).
  - `Gemma-4-26B-A4B` — Sparse MoE (25.2B total, 3.8B active, multimodal, native tool calls).
  - `Inkling-2-Mini` — Looped Sparse MoE (26.4B total, 3.4B active, middle layers looped 3×, multimodal, single-tool JSON mode, always thinking).
  - `Nemotron-3-Nano` — Hybrid Mamba-2 SSM + MoE (31.6B total, 3.2B active, text-only, native tool calls).

---

## Experiment 1: Control Scaling Across Four Architectures (`text`, 72 Runs)

This stage serves as a default-setting control-scaling and hardware-throughput baseline across all four architectures on `Lift` and `Stack` (`direct`, `keypose`, and `skills`; `N = 3` seeds per configuration). Because `Qwen3.8` and `Nemotron` ran with Thinking OFF while `Inkling` and `Gemma-4` ran with default Thinking ON, architecture and reasoning mode are entangled here; Experiment 3 separates them directly.

| Model | Architecture | Overall SR | Avg Turns | Avg LLM Latency | Decode Speed | Peak VRAM |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: |
| `Inkling-2-Mini` | Looped Sparse MoE | **100%** (18/18) | **4.8** | 40.1 s | 39.7 tok/s | 16.5 GB |
| `Qwen3.8-27B` | Dense | **94%** (17/18) | 5.8 | 23.9 s | 13.2 tok/s | **16.2 GB** |
| `Gemma-4-26B-A4B` | Sparse MoE | 72% (13/18) | 6.8 | 61.6 s | 51.8 tok/s | 17.2 GB |
| `Nemotron-3-Nano` | Hybrid SSM + MoE | 44% (8/18) | 9.2 | **7.2 s** | **67.5 tok/s** | 17.7 GB |

![Control Abstraction Scaling on L4](assets/l4/abstraction_scaling.png)

![Success Rate vs Tokens and Latency on L4](assets/l4/latency_vs_success.png)

- **High-level skills equalize accuracy and expose hardware speed.** Every architecture reaches 100% under `skills`, with `Nemotron-3-Nano` completing episodes in 1.3 s on average—more than five times faster than dense `Qwen3.8-27B` (7.0 s).
- **Sparse MoE models decode 3–5× faster than dense, while layer looping adds overhead.** At matched VRAM, dense `Qwen3.8` (27.8B active) runs at 13.2 tok/s, while the three sparse models (3.2–3.8B active) run much faster: `Inkling-2-Mini` (3.4B active, 39.7 tok/s), `Gemma-4` (3.8B active, 51.8 tok/s), and `Nemotron` (3.2B active, 67.5 tok/s). `Inkling` is slower than `Gemma-4` despite fewer active parameters, plausibly because its middle layers execute three times per token.
- **Low-level control separates models under default settings.** Only `Inkling-2-Mini` solved all 18 episodes including `Stack` under `direct` control, while sparse `Nemotron-3-Nano` was the weakest overall (44%). Self-hosting `Qwen3.8-27B` also saw `Stack` `keypose` rise from 33% on the earlier Groq API run to 100%, though that comparison rests on 3 episodes and also changed serving mode (JSON vs. native tool calling), temperature (`0.2` vs. `0.0`), and quantization.

---

## Experiment 2: Raw Vision vs. Calibrated RGB-D Tools vs. Oracle Text (129 Runs)

Moving beyond `Lift`, this stage evaluates the three multimodal models with thinking enabled on `Stack` and `PickPlaceCan` across `keypose` and `skills` (`N = 5` seeds for `text` and `vision_tools`, plus `N = 3` on `Stack` `skills` for raw `vision`).

| Obs Mode | Control | Model | Success Rate | Avg Turns | Perc Calls | Avg LLM Latency | Avg Tokens |
| :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: |
| `vision` *(Stack)* | `skills` | `Qwen3.8-27B` | **0%** (0/3) | 1.0 | 0.0 | 69.7 s | 2,009 |
| `vision` *(Stack)* | `skills` | `Inkling-2-Mini` | **0%** (0/3) | 6.0 | 0.0 | 146.2 s | 12,978 |
| `vision` *(Stack)* | `skills` | `Gemma-4-26B-A4B` | **0%** (0/3) | 3.0 | 0.0 | 38.7 s | 4,704 |
| `vision_tools` | `skills` | `Qwen3.8-27B` | **100%** (10/10) | **3.3** | **2.1** | 91.1 s | **6,244** |
| `vision_tools` | `skills` | `Inkling-2-Mini` | **100%** (10/10) | 4.5 | 2.3 | 35.1 s | 8,599 |
| `vision_tools` | `skills` | `Gemma-4-26B-A4B` | 90% (9/10) | 5.0 | 2.3 | **34.4 s** | 8,227 |
| `text` *(oracle)* | `skills` | `Qwen3.8-27B` | **100%** (10/10) | **2.0** | 0.0 | 56.3 s | 2,860 |
| `text` *(oracle)* | `skills` | `Inkling-2-Mini` | **100%** (10/10) | **2.0** | 0.0 | 36.8 s | 3,763 |
| `text` *(oracle)* | `skills` | `Gemma-4-26B-A4B` | **100%** (10/10) | **2.0** | 0.0 | **17.1 s** | **2,367** |
| `vision_tools` | `keypose` | `Qwen3.8-27B` | **90%** (9/10) | **10.5** | 2.2 | 185.6 s | 30,181 |
| `vision_tools` | `keypose` | `Gemma-4-26B-A4B` | 60% (6/10) | **10.5** | **2.1** | **70.6 s** | **22,475** |
| `vision_tools` | `keypose` | `Inkling-2-Mini` | 50% (5/10) | 12.0 | 2.8 | 91.6 s | 31,706 |
| `text` *(oracle)* | `keypose` | `Inkling-2-Mini` | **100%** (10/10) | **9.1** | 0.0 | **55.6 s** | **16,871** |
| `text` *(oracle)* | `keypose` | `Qwen3.8-27B` | 60% (6/10) | 11.3 | 0.0 | 192.9 s | 23,664 |
| `text` *(oracle)* | `keypose` | `Gemma-4-26B-A4B` | 50% (5/10) | 11.6 | 0.0 | 70.6 s | 20,454 |

![Modality Comparison and Latency Pareto on L4](assets/l4_v2/modality_comparison.png)

- **Calibrated RGB-D tools match near-oracle `skills` accuracy at a modest turn overhead.** Across `Stack` and `PickPlaceCan`, `vision_tools` reaches 97% (29/30; 14/15 on `Stack` alone), close to oracle `text` (30/30), at a cost of 1.3 to 3.0 extra turns and roughly 2–3× more tokens.
- **Raw `vision` baseline caveat (0/9 on `Stack` `skills`).** None of the three models solved `Stack` from raw RGB images alone, but this baseline was largely confounded by its 1,024-token per-turn cap: `Qwen3.8` (1 turn, 1,024 output tokens) and `Inkling` (6 turns, 6 × 1,024 output tokens) hit the cap inside thinking before moving the robot (`sim_time < 0.5 s`). Only `Gemma-4` actually executed robot motions here (3 turns, ~670 output tokens per turn, then stopping without solving), while `Inkling` moved the robot in an earlier uncapped diagnostic run and still scored 0/8.
- **Parallel tool calling matters when turns are tight.** `Qwen3.8-27B` batched both RGB-D queries in one turn and reached 95% (19/20) across `vision_tools`. Every one of `Inkling`'s five failures occurred on `Stack` `vision_tools` `keypose`, where single-tool JSON mode forced sequential perception turns and hit the 14-turn budget.
- **Visual feedback complicates the `vision_tools` vs. `text` comparison.** Under Thinking ON `keypose`, `vision_tools` actually outscored oracle `text` for both `Qwen3.8` (9/10 vs. 6/10) and `Gemma-4` (6/10 vs. 5/10). Beyond small-sample noise (`n = 10`), `vision_tools` gives the model front and wrist RGB images after each move to verify grasps visually, and differs slightly in prompt wording and object reference points (visible-surface bounding-box midpoints vs. simulator body centers).

---

## Experiment 3: Complete Thinking OFF vs. Thinking ON Ablation (240-Run Matrix: 120 New + 120 from Exp. 2)

To measure when explicit reasoning helps versus when it adds latency or overthinking, we ran 120 new episodes—Thinking OFF for `Qwen3.8-27B`, `Gemma-4-26B-A4B`, and `Nemotron-3-Nano`, plus Thinking ON for `Nemotron-3-Nano`—and combined them with the 120 Thinking-ON episodes from Experiment 2 (`Stack` and `PickPlaceCan`, `keypose` and `skills`, `N = 5` shared seeds per cell). Every Thinking-OFF server was probed beforehand to verify zero reasoning tokens were emitted; live probing confirmed that `Inkling-2-Mini` is an **always-thinking** model with no Thinking-OFF mode.

| Model | Scope | Thinking OFF SR | Thinking ON SR | Latency (OFF → ON) | Avg Turns (OFF → ON) |
| :--- | :--- | ---: | ---: | ---: | ---: |
| `Qwen3.8-27B` | `text` + `vision_tools` (40 eps) | 85% (34/40) | **88%** (35/40) | **26.8 s** → 131.5 s | **5.9** → 6.8 |
| `Gemma-4-26B-A4B` | `text` + `vision_tools` (40 eps) | **78%** (31/40) | 75% (30/40) | **5.5 s** → 48.2 s | **6.1** → 7.3 |
| `Nemotron-3-Nano` | `text` only (20 eps) | **65%** (13/20) | 0% (0/20)* | **5.4 s** → 24.4 s | 7.1 → 1.1 |
| `Inkling-2-Mini` | `text` + `vision_tools` (40 eps) | *not supported* | **88%** (35/40) | 54.8 s *(ON only)* | 6.9 *(ON only)* |

*\*All 20 `Nemotron-3-Nano` Thinking-ON episodes hit the 2,048-token per-turn cap (19 on Turn 1 at 87.5 tok/s, 1 on Turn 2), so 0/20 reflects budget exhaustion rather than reasoning quality.*

![Thinking OFF vs Thinking ON Ablation](assets/l4_v2/thinking_ablation.png)

1. **On high-level `skills`, thinking adds 5–10× latency with zero accuracy gain.** `Qwen3.8` (20/20) and `Gemma-4` (19/20) keep identical accuracy with Thinking OFF while running much faster (`Gemma-4` averages 1.6 s on `text` and 3.5 s on `vision_tools`; `Qwen3.8` drops from 73.7 s to 13.1 s).
2. **Efficiency depends on reasoning mode as much as architecture.** Always-thinking `Inkling-2-Mini` (35/40, 54.8 s) ties `Qwen3.8` Thinking ON (35/40, 131.5 s) at less than half the latency, but `Qwen3.8` Thinking OFF reaches almost the same accuracy (34/40) in 26.8 s—roughly twice as fast as `Inkling`. Meanwhile, `Gemma-4` Thinking OFF reaches 31/40 in just 5.5 s, whereas sparse `Nemotron` lags behind at 13/20 (`text` only, 100% on `skills` in 1.6 s).
3. **On `keypose`, the OFF vs. ON accuracy shift is suggestive but underpowered (`n = 10` per cell).** Because seeds are shared across modes, we report paired outcomes `(both OK, OFF-only, ON-only, both fail)`:
   - Oracle `text` `keypose`: `Gemma-4` 10/10 OFF vs. 5/10 ON `(5, 5, 0, 0)`, exact McNemar `p = 0.063`; `Qwen3.8` 8/10 OFF vs. 6/10 ON `(4, 4, 2, 0)`, `p = 0.688`.
   - `vision_tools` `keypose`: `Qwen3.8` 6/10 OFF vs. 9/10 ON `(5, 1, 4, 0)`, `p = 0.375`; `Gemma-4` 2/10 OFF vs. 6/10 ON `(1, 1, 5, 3)`, `p = 0.219`.
   - Even pooled across both models (`n = 20` paired episodes), both opposite-direction shifts sit at paired McNemar `p = 0.065`. Treat this as a plausible hypothesis—overthinking on oracle text vs. visual verification on RGB-D—that needs more seeds before drawing a firm rule.
4. **Token-budget caveat on `Nemotron-3-Nano` Thinking ON.** Every `Nemotron` Thinking-ON run hit the 2,048-token cap without finishing its turn (19/20 on Turn 1, 1/20 on Turn 2), whereas with Thinking OFF it solved 10/10 `skills` episodes in 1.6 s. This shows `Nemotron`'s thinking trace does not fit a 2,048-token budget, not that its reasoning fails in general.

---

## Sampled Reasoning Traces (Real Failures & Successes)

Below are verbatim excerpts from captured L4 episodes showing how thinking succeeds—and how it goes wrong.

### Failure 1 — Overthinking & Talking Itself Out of Releasing (`Qwen3.8-27B`, Thinking ON)
*Task: `Stack` | `text` | `keypose` | seed 0 → **FAIL** (14 turns, 5,171 output tokens; solved in 7 turns with Thinking OFF)*

- **Turns 5–9 (good recovery):** After initially closing slightly too high, Qwen diagnoses the cube height (`"My gripper was at z=0.845, which is above the top of the cube"`), re-grasps cleanly, and lifts the red cube right over the green cube.
- **Turn 13 (hesitation):** With the red cube already sitting cleanly above the green cube (`z = 0.869` vs. `0.824`), Qwen writes:
  > *"Let me release. Actually, let me lower it just a tiny bit more to make sure it's in contact, then release."* → calls `move_to_pose(z=0.86)` instead of opening.
- **Turn 14 (self-sabotage):**
  > *"Hmm, this means the red cube is actually sinking into the green cube... Let me lift up first."* → lifts all the way back up to `z = 0.95` and runs out of turns.

### Failure 2 — Turn-1 Thinking Loop (`Nemotron-3-Nano`, Thinking ON)
*Task: `Stack` | `text` | `skills` | seed 0 → **FAIL** (1 turn, 2,048 output tokens; solved in 2 turns / 1.6 s with Thinking OFF)*

- On a two-call `skills` task, `Nemotron` spends all 2,048 tokens on Turn 1 debating release heights that `place()` already handles automatically:
  > *"...Actually the green cube's top is at 0.860 (if height 0.05). So placing at 0.86 is exactly at the top surface? That might cause collision. Better to place at 0.87 or 0.88."* → hits token limit with **no tool call emitted**.

### Failure 3 — Sequential Tool Calls & Forgotten `open` (`Inkling-2-Mini`, Thinking ON)
*Task: `Stack` | `vision_tools` | `keypose` | seed 0 → **FAIL** (14 turns, 3 perception calls)*

- Because `Inkling` uses single-tool JSON mode, Turns 2–3 go to separate `get_object_position` calls. After dropping the cube mid-move, on Turn 12 it notes `"Actually the gripper is already closed"` yet still calls `set_gripper("close")` again instead of opening first, hitting the 14-turn limit.

### Success 1 — Parallel RGB-D Grounding + Visual Verification (`Qwen3.8-27B`, Thinking ON)
*Task: `PickPlaceCan` | `vision_tools` | `skills` | seed 0 → **SUCCESS** (3 turns, 786 output tokens)*

- **Turn 1:** Calls `get_object_position("can")` and `get_object_position("target_bin")` **in parallel**.
- **Turn 2:** Cross-checks the 3D numbers against the front camera before grasping:
  > *"Wait, the target bin position seems odd — y=0.399 is quite far to the right. Let me look at the image. The left image shows the source bin (left table) with the red can, and to the right there's a divider wall... Let me pick the can first."* → calls `pick(0.057, -0.274, 0.864)`.
- **Turn 3:** Verifies the grasp in the wrist camera and checks clearance before placing:
  > *"The gripper is closed and the can appears to be grasped (visible in the wrist camera). The EEF is at z=1.139, which is above the required 1.05 for lateral movement."* → calls `place(0.202, 0.399, 0.864)` → `success: true`.

### Success 2 — Decisive Spatial Waypoint Planning (`Inkling-2-Mini`, Thinking ON)
*Task: `Stack` | `text` | `keypose` | seed 0 → **SUCCESS** (8 turns, 2,858 output tokens)*

- On the exact same seed where `Qwen3.8` overthought and failed, `Inkling` infers cube height cleanly from table height (`0.80`) and cube center (`0.82`), grasps on the first try (`z = 0.835`), lifts to `0.98`, lowers to `0.885` above the green cube, and opens decisively on Turn 8 (`success: true`).

---

<details>
<summary>Earlier Cloud-API Baseline (Groq + Gemini, <code>Lift</code> + <code>Stack</code>, 90 Runs)</summary>

Before self-hosting on L4, we benchmarked `gpt-oss-20b`, `qwen3.8-27b`, `gpt-oss-120b` (Groq) and `gemini-3.5-flash-lite` (Gemini API) on `Lift` and `Stack` (`N = 3`).

![API Control Abstraction Scaling](assets/abstraction_scaling.png)

![API Success Rate vs Tokens and Cost](assets/cost_vs_success.png)

![API Text vs Vision](assets/text_vs_vision.png)

- Under `text` + `skills`, all four API models reached 100% in 1.5 average turns (`$0.00012–$0.00039` per episode), cutting token usage 10–15× compared to `direct`.
- On `gemini-3.5-flash-lite`, raw `vision` increased token usage 12–28× and cost 11–22× while dropping `Stack` success to 0–33%.
- Groq's XML tool parser stripped negative signs on `qwen/qwen3.8-27b`, requiring JSON mode to restore `skills` to 100%; self-hosting on L4 later saw `Stack` `keypose` rise from 33% to 100% (`n = 3`, though serving mode, temperature, and quantization also changed).

</details>

---

## Repository Structure

```
rua_sandbox/
├── config.py                # Experiment configs, task goals, and local L4 model presets
├── harness.py               # MuJoCo/robosuite bridge (direct, keypose, skills, 4-DOF yaw, RGB-D tool)
├── tools.py                 # Tool schemas for motion control and calibrated RGB-D localization
├── agent.py                 # Closed-loop agent (llama-server, vLLM, Gemini, Groq) + trace logging
├── benchmark.py             # Multi-seed sweep runner with incremental checkpointing
├── serve_local.py           # llama-server lifecycle manager and preset registry
├── run_l4_sweep.py          # Sequential single-GPU runner (loads/unloads one model at a time)
├── plot_results.py          # Generates tables and summary plots from results/*.json
├── test_harness.py          # Zero-API unit tests (determinism, physics skills, RGB-D, JSON parser)
├── colab_l4_benchmark.ipynb # End-to-end Google Colab L4 notebook
└── assets/                  # Rollout GIFs and benchmark plots
```

## Quick Reproduction

```bash
python3.11 -m venv .venv
.venv/bin/pip install -r requirements.txt

# 1. Run unit tests (no GPU or API key required)
MUJOCO_GL=osmesa .venv/bin/python test_harness.py

# 2. Run the multimodal L4 sweep (optional: set RUA_TRACE_DIR=results/traces to save reasoning traces)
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
