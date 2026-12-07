"""Zero-API sanity tests verifying seeded reproducibility and physics skill execution."""

from types import SimpleNamespace

import numpy as np

from agent import extract_token_usage, obs_to_content
from harness import RobotHarness


def test_seeded_determinism() -> None:
    h = RobotHarness(env_name="Lift", render_obs=False, record_video=False)
    try:
        h.reset(seed=42)
        s1 = h.get_text_state()
        h.reset(seed=42)
        s2 = h.get_text_state()
        assert s1["objects"]["red_cube"] == s2["objects"]["red_cube"], (
            f"Non-deterministic reset: {s1} vs {s2}"
        )
    finally:
        h.close()


def test_lift_pick_skill() -> None:
    h = RobotHarness(env_name="Lift", render_obs=False, record_video=False)
    try:
        h.reset(seed=0)
        cx, cy, cz = h.get_text_state()["objects"]["red_cube"]
        h.pick(cx, cy, cz)
        end = h.get_text_state()
        assert end["success"], f"Lift pick() failed: {end}"
    finally:
        h.close()


def test_stack_pick_and_place_skills() -> None:
    h = RobotHarness(env_name="Stack", render_obs=False, record_video=False)
    try:
        h.reset(seed=0)
        objs = h.get_text_state()["objects"]
        h.pick(*objs["red_cube_A"])
        h.place(*objs["green_cube_B"])
        end = h.get_text_state()
        assert end["success"], f"Stack pick()+place() failed: {end}"
    finally:
        h.close()


def test_observation_and_token_helpers() -> None:
    h = RobotHarness(env_name="Lift", render_obs=False, record_video=False)
    try:
        obs = h.reset(seed=0)
        txt = obs_to_content(h, obs, "text")
        assert len(txt) == 1 and "red_cube" in txt[0]["text"]

        obs_img = {**obs, "image": np.zeros((256, 512, 3), dtype=np.uint8)}
        vis = obs_to_content(h, obs_img, "vision")
        assert len(vis) == 2 and vis[1]["mime_type"] == "image/jpeg"
        assert "red_cube" not in vis[0]["text"]

        dummy = SimpleNamespace(
            usage=SimpleNamespace(prompt_token_count=120, response_token_count=30, thoughts_token_count=10)
        )
        assert extract_token_usage(dummy) == (120, 40)
        assert extract_token_usage(SimpleNamespace()) == (0, 0)
    finally:
        h.close()


if __name__ == "__main__":
    for fn in (
        test_seeded_determinism,
        test_lift_pick_skill,
        test_stack_pick_and_place_skills,
        test_observation_and_token_helpers,
    ):
        fn()
        print(f"PASS: {fn.__name__}")
    print("\nAll harness & helper tests passed!")
