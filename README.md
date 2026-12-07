# Efficient LLM Control Stack for Robot Manipulation (MuJoCo + robosuite)

![Gemini LLM Robot Rollout (Front + Wrist Cameras)](assets/lift_rollout.gif)

*Closed-loop Franka Panda rollout controlled by Gemini (`agentview` front camera + `eye-in-hand` wrist camera).*

A lightweight research framework and benchmark for evaluating **LLM-driven robot manipulation** on a simulated Franka Panda arm with a parallel gripper (`robosuite` / `MuJoCo`).

The goal is to measure **task success alongside wall-clock time, token usage, and API cost** across three design axes:

1. **Observation modality**: structured `text` state vs. multi-view `vision` (front + wrist RGB).
2. **Control abstraction**:
   - `direct`: relative end-effector deltas (`move_ee`) + `set_gripper`
   - `keypose`: sparse absolute 3D poses (`move_to_pose`) + `set_gripper`
   - `skills`: high-level manipulation primitives (`pick`, `place`)
3. **Model size**: lightweight models (e.g., `gemini-3.5-flash-lite`) vs. larger reasoning models.

## Project Structure

```
rua_sandbox/
├── config.py        # ExperimentConfig, EpisodeResult, task goals, pricing table
├── harness.py       # RobotHarness (MuJoCo/robosuite bridge: direct, keypose, skills)
├── tools.py         # Tool schemas for direct / keypose / skills control modes
├── agent.py         # Closed-loop LLM agent with latency & token cost tracking
├── benchmark.py     # Multi-seed sweep runner + Markdown summary reporter
├── demo_headless.py # Scripted Lift baseline (saves MP4 + PNG snapshots)
├── demo_live.py     # Interactive macOS 3D viewer (`mjpython`)
└── requirements.txt
```

## Setup

```bash
cd rua_sandbox
python3.11 -m venv .venv
.venv/bin/pip install -r requirements.txt
export GEMINI_API_KEY="your-key-here"
```

## Usage

### Single episode
```bash
.venv/bin/python agent.py --env Lift --obs-mode text --control-mode keypose --model gemini-3.5-flash-lite --seed 0 --save-video
```

### Multi-seed benchmark sweep
```bash
.venv/bin/python benchmark.py \
  --envs Lift Stack \
  --obs-modes text vision \
  --control-modes direct keypose skills \
  --models gemini-3.5-flash-lite \
  --episodes 5
```

### Quick simulator sanity checks
```bash
.venv/bin/python demo_headless.py   # Headless scripted Lift -> outputs/lift_demo.mp4
.venv/bin/mjpython demo_live.py     # Interactive 3D viewer on macOS
```

## Benchmark Results

*(Populate after running `benchmark.py`)*

| Task | Obs Mode | Control Mode | Model | Success Rate | Avg Turns | Avg Wall-Clock (s) | Avg Tokens | Avg Cost ($) |
| :--- | :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: |
| Lift | text | direct | — | — | — | — | — | — |
| Lift | text | keypose | — | — | — | — | — | — |
| Lift | text | skills | — | — | — | — | — | — |
| Lift | vision | direct | — | — | — | — | — | — |
| Stack | text | skills | — | — | — | — | — | — |
