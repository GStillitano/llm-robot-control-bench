"""Configuration, task specs, local L4 model presets, and result dataclasses for the RUA benchmark."""

from dataclasses import asdict, dataclass
from typing import Literal

ObsMode = Literal["text", "vision", "vision_tools"]
ControlMode = Literal["direct", "keypose", "skills"]
EnvName = Literal["Lift", "Stack", "PickPlaceCan", "NutAssemblyRound"]
ToolMode = Literal["auto", "native", "json"]


@dataclass(frozen=True)
class LocalModelPreset:
    """Verified metadata and default llama-server/HF serving recipe for an L4 (24 GB) model."""

    preset_id: str
    arch_family: str
    display_name: str
    total_params_b: float
    active_params_b: float
    supports_vision: bool
    backend: Literal["llama_server", "vllm", "hf"]
    hf_repo: str
    ctx_size: int = 16384
    default_tool_mode: ToolMode = "native"
    extra_server_args: tuple[str, ...] = ()
    notes: str = ""


# Focused 4-architecture L4 matrix (~25-32B total, ~16-20 GB Q4 VRAM) + optional 4B/looped ablations.
LOCAL_MODEL_PRESETS: dict[str, LocalModelPreset] = {
    "dense-qwen3.8-27b": LocalModelPreset(
        preset_id="dense-qwen3.8-27b",
        arch_family="Dense (Hybrid DeltaNet)",
        display_name="Qwen3.8-27B",
        total_params_b=27.8,
        active_params_b=27.8,
        supports_vision=True,
        backend="llama_server",
        hf_repo="unsloth/Qwen3.8-27B-GGUF:UD-Q4_K_M",
        ctx_size=12288,
        default_tool_mode="native",
        extra_server_args=(),
        notes=(
            "Same model as the Groq API baseline (16.56 GB UD-Q4_K_M + 0.93 GB mmproj). "
            "3:1 Gated DeltaNet + full attention keeps KV cache small on 24 GB L4; thinking enabled by default."
        ),
    ),
    "dense-qwen3-vl-4b": LocalModelPreset(
        preset_id="dense-qwen3-vl-4b",
        arch_family="Dense Transformer",
        display_name="Qwen3-VL-4B",
        total_params_b=4.0,
        active_params_b=4.0,
        supports_vision=True,
        backend="llama_server",
        hf_repo="Qwen/Qwen3-VL-4B-Instruct-GGUF:Q4_K_M",
        ctx_size=16384,
        default_tool_mode="native",
        notes="Optional active-parameter-matched (~4B) dense multimodal baseline (~3 GB Q4_K_M; ~8 GB BF16).",
    ),
    "moe-gemma4-26b-a4b": LocalModelPreset(
        preset_id="moe-gemma4-26b-a4b",
        arch_family="Sparse MoE",
        display_name="Gemma-4-26B-A4B",
        total_params_b=25.2,
        active_params_b=3.8,
        supports_vision=True,
        backend="llama_server",
        hf_repo="unsloth/gemma-4-26B-A4B-it-GGUF:UD-Q4_K_M",
        ctx_size=16384,
        default_tool_mode="native",
        notes="Multimodal Sparse MoE (16.95 GB UD-Q4_K_M + 1.19 GB mmproj; use -ctk q8_0 -ctv q8_0 on 24 GB L4).",
    ),
    "looped-inkling2-mini": LocalModelPreset(
        preset_id="looped-inkling2-mini",
        arch_family="Looped Sparse MoE",
        display_name="Inkling-2-Mini",
        total_params_b=26.4,
        active_params_b=3.4,
        supports_vision=True,
        backend="llama_server",
        hf_repo="unsloth/Inkling-2-Mini-GGUF:UD-Q4_K_M",
        ctx_size=12288,
        default_tool_mode="json",
        notes=(
            "24 physical layers with middle 12 looped 3x (48 logical layers; 16.61 GB UD-Q4_K_M + 0.64 GB mmproj). "
            "Mainline llama.cpp (post-Nov 2026) supports inkling2 + indexed-bias FlashAttention."
        ),
    ),
    "hybrid-nemotron3-nano": LocalModelPreset(
        preset_id="hybrid-nemotron3-nano",
        arch_family="Hybrid Mamba-2 + MoE",
        display_name="Nemotron-3-Nano-30B-A3B",
        total_params_b=31.6,
        active_params_b=3.2,
        supports_vision=False,
        backend="llama_server",
        hf_repo="unsloth/Nemotron-3-Nano-30B-A3B-GGUF:IQ4_XS",
        ctx_size=12288,
        default_tool_mode="native",
        extra_server_args=("--reasoning-budget", "0"),
        notes="Hybrid Mamba-2 SSM + Attention + MoE (18.17 GB IQ4_XS fits 23 GiB L4; Q4_K_M is 24.57 GB and OOMs).",
    ),
    "looped-ouro-2.6b": LocalModelPreset(
        preset_id="looped-ouro-2.6b",
        arch_family="Pure Looped Transformer",
        display_name="Ouro-2.6B-Thinking",
        total_params_b=2.6,
        active_params_b=2.6,
        supports_vision=False,
        backend="hf",
        hf_repo="ByteDance/Ouro-2.6B-Thinking",
        ctx_size=8192,
        default_tool_mode="json",
        notes="Optional BF16 (~5.2 GB) loop-depth ablation sweeping total_ut_steps in {1, 2, 3, 4}.",
    ),
}


# Official API Standard Paid Tier pricing (USD per 1M input / output tokens).
# Local/self-hosted models default to (0.0, 0.0) in estimate_cost_usd.
MODEL_PRICING_PER_1M: dict[str, tuple[float, float]] = {
    # Gemini API
    "gemini-3.5-flash-lite": (0.30, 2.50),
    "gemini-3.8-flash": (0.75, 3.75),      # intro rate through Dec 31, 2026 ($1.50/$7.50 after)
    "gemini-4-hydrogen": (1.50, 7.50),
    "gemini-4-neon": (3.00, 15.00),
    "gemini-4-argon": (4.00, 20.00),
    "gemini-4-carbon": (4.00, 20.00),
    # Groq (open-weights models)
    "groq/openai/gpt-oss-20b": (0.075, 0.30),
    "groq/qwen/qwen3.8-27b": (0.20, 0.60),
    "groq/openai/gpt-oss-120b": (0.15, 0.60),
}


TASK_GOALS: dict[str, str] = {
    "Lift": "Pick up the red cube from the table and lift it into the air.",
    "Stack": "Pick up the red cube (cubeA) and stack it cleanly on top of the green cube (cubeB).",
    "PickPlaceCan": "Pick up the red can from the source bin and place it inside the target bin.",
    "NutAssemblyRound": "Pick up the round nut by its handle and insert its circular hole cleanly onto the round peg.",
}

TASK_PERCEPTION_TARGETS: dict[str, list[str]] = {
    "Lift": ["red_cube"],
    "Stack": ["red_cube_A", "green_cube_B"],
    "PickPlaceCan": ["can", "target_bin"],
    "NutAssemblyRound": ["round_nut_center", "round_nut_handle", "round_peg"],
}


@dataclass(frozen=True)
class ExperimentConfig:
    env_name: EnvName = "Lift"
    obs_mode: ObsMode = "text"
    control_mode: ControlMode = "keypose"
    model: str = "gemini-3.5-flash-lite"
    thinking_level: str = "low"
    temperature: float = 0.0
    max_turns: int = 15
    horizon: int = 1800
    save_video: bool = False
    tool_mode: ToolMode = "auto"
    base_url: str | None = None
    loop_steps: int | None = None
    max_tokens: int | None = None
    enable_thinking: bool | None = None


@dataclass
class EpisodeResult:
    env_name: str
    obs_mode: str
    control_mode: str
    model: str
    seed: int
    success: bool
    turns: int
    sim_steps: int
    wall_clock_s: float
    input_tokens: int
    output_tokens: int
    estimated_cost_usd: float
    error: str | None = None
    llm_latency_s: float | None = None
    sim_time_s: float | None = None
    tokens_per_s: float | None = None
    peak_vram_mb: float | None = None
    tool_mode: str | None = None
    loop_steps: int | None = None
    perception_calls: int = 0

    def to_dict(self) -> dict:
        return asdict(self)


def estimate_cost_usd(model: str, input_tokens: int, output_tokens: int) -> float:
    """Estimate USD cost for a single episode from token counts."""
    in_price, out_price = MODEL_PRICING_PER_1M.get(model, (0.0, 0.0))
    return (input_tokens * in_price + output_tokens * out_price) / 1_000_000.0
