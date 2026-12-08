"""Configuration, task specs, and result dataclasses for the RUA benchmark."""

from dataclasses import asdict, dataclass
from typing import Literal

ObsMode = Literal["text", "vision"]
ControlMode = Literal["direct", "keypose", "skills"]
EnvName = Literal["Lift", "Stack", "PickPlaceCan"]


# Official API Standard Paid Tier pricing (USD per 1M input / output tokens).
MODEL_PRICING_PER_1M: dict[str, tuple[float, float]] = {
    # Gemini API
    "gemini-3.5-flash-lite": (0.30, 2.50),
    "gemini-3.8-flash": (0.75, 3.75),      # intro rate through Dec 31, 2026 ($1.50/$7.50 after)
    "gemini-4-hydrogen": (1.50, 7.50),
    "gemini-4-neon": (3.00, 15.00),
    "gemini-4-argon": (4.00, 20.00),
    "gemini-4-carbon": (4.00, 20.00),
    # Groq (open-weights models)
    "groq/llama-3.1-8b-instant": (0.05, 0.08),
    "groq/qwen/qwen3-32b": (0.29, 0.59),
    "groq/llama-3.3-70b-versatile": (0.59, 0.79),
    "groq/meta-llama/llama-4-scout-17b-16e-instruct": (0.11, 0.34),
    "groq/meta-llama/llama-4-maverick-17b-128e-instruct": (0.20, 0.60),
}


TASK_GOALS: dict[str, str] = {
    "Lift": "Pick up the red cube from the table and lift it into the air.",
    "Stack": "Pick up the red cube (cubeA) and stack it cleanly on top of the green cube (cubeB).",
    "PickPlaceCan": "Pick up the red can and place it into the target bin.",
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
    horizon: int = 1000
    save_video: bool = False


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

    def to_dict(self) -> dict:
        return asdict(self)


def estimate_cost_usd(model: str, input_tokens: int, output_tokens: int) -> float:
    """Estimate USD cost for a single episode from token counts."""
    in_price, out_price = MODEL_PRICING_PER_1M.get(model, (0.0, 0.0))
    return (input_tokens * in_price + output_tokens * out_price) / 1_000_000.0
