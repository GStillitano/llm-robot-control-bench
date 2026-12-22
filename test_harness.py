"""Zero-API unit and end-to-end tests for MuJoCo physics, local OpenAI-compatible serving, resume, and plotting."""

import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from agent import (
    extract_token_usage,
    normalize_chat_completions_url,
    obs_to_content,
    parse_json_tool_call,
    run_episode,
)
from benchmark import format_summary_table, run_sweep
from config import ExperimentConfig, LOCAL_MODEL_PRESETS
from harness import RobotHarness
from serve_local import build_llama_server_cmd, wait_for_server

try:
    import plot_results
except ImportError:
    plot_results = None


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


def test_json_tool_parser_and_url_helpers() -> None:
    # 1. Clean JSON with negative coordinates
    name, args = parse_json_tool_call('{"name": "pick", "arguments": {"x": -0.025, "y": -0.011, "z": 0.82}}')
    assert name == "pick" and args == {"x": -0.025, "y": -0.011, "z": 0.82}

    # 2. Thinking block + markdown code fence (common in reasoning/looped open models)
    wrapped = (
        "<think>Cube is at [-0.03, 0.02, 0.82]. I should pick it.</think>\n"
        "```json\n"
        '{"name": "pick", "arguments": {"x": -0.03, "y": 0.02, "z": 0.82}}\n'
        "```"
    )
    name, args = parse_json_tool_call(wrapped)
    assert name == "pick" and args["x"] == -0.03

    # 3. Prose with earlier example object -> picks last valid tool call
    prose = 'Example {"name": "wrong", "arguments": {}} then actual {"name": "place", "arguments": {"x": 0.0, "y": 0.0, "z": 0.82}}'
    name, args = parse_json_tool_call(prose)
    assert name == "place" and args["z"] == 0.82

    # 4. URL normalization
    assert normalize_chat_completions_url("http://127.0.0.1:8080") == "http://127.0.0.1:8080/v1/chat/completions"
    assert normalize_chat_completions_url("http://127.0.0.1:8080/v1") == "http://127.0.0.1:8080/v1/chat/completions"
    assert normalize_chat_completions_url("http://127.0.0.1:8080/v1/chat/completions") == "http://127.0.0.1:8080/v1/chat/completions"


def _extract_state_from_last_user_msg(payload: dict) -> dict:
    for msg in reversed(payload["messages"]):
        if msg["role"] == "user":
            content = msg["content"]
            text = content if isinstance(content, str) else " ".join(
                b["text"] for b in content if b.get("type") == "text"
            )
            start = text.find("{")
            if start != -1:
                return json.loads(text[start:])
    return {}


def test_local_server_end_to_end_and_resume() -> None:
    recorded_requests: list[tuple[str, dict]] = []

    def fake_openai_compat_chat(url, api_key, payload, max_retries=4, base_delay_s=5.0, timeout_s=120.0):
        recorded_requests.append((url, payload))
        call_idx = len(recorded_requests)
        model = payload["model"]

        # Case A: Native tool calling on Lift | text | skills
        if model == "dense-qwen3-vl-4b" and "tools" in payload:
            st = _extract_state_from_last_user_msg(payload)
            x, y, z = st["objects"]["red_cube"]
            return {
                "choices": [{
                    "message": {
                        "role": "assistant",
                        "content": None,
                        "tool_calls": [{
                            "id": f"call_{call_idx}",
                            "type": "function",
                            "function": {"name": "pick", "arguments": json.dumps({"x": x, "y": y, "z": z})},
                        }],
                    }
                }],
                "usage": {"prompt_tokens": 220, "completion_tokens": 24},
            }, 0.0

        # Case B: JSON tool mode with <think> trace on Stack | text | skills (2 turns: pick then place)
        if model == "looped-inkling2-mini":
            asst_turns = sum(1 for m in payload["messages"] if m["role"] == "assistant")
            st = _extract_state_from_last_user_msg(payload)
            if asst_turns == 0:
                x, y, z = st["objects"]["red_cube_A"]
                content = f'<think>Pick cubeA first.</think>{{"name": "pick", "arguments": {{"x": {x}, "y": {y}, "z": {z}}}}}'
            else:
                x, y, z = st["objects"]["green_cube_B"]
                content = f'<think>Now place on cubeB.</think>{{"name": "place", "arguments": {{"x": {x}, "y": {y}, "z": {z}}}}}'
            return {
                "choices": [{"message": {"role": "assistant", "content": content}}],
                "usage": {"prompt_tokens": 300, "completion_tokens": 45},
            }, 0.0

        # Case C: Vision + JSON tool mode (2 turns to verify turn 2 receives updated image_url)
        if model == "vision-json-test":
            asst_turns = sum(1 for m in payload["messages"] if m["role"] == "assistant")
            if asst_turns == 0:
                content = '{"name": "move_ee", "arguments": {"dx": 0.0, "dy": 0.0, "dz": 0.02}}'
            else:
                last_user = [m for m in payload["messages"] if m["role"] == "user"][-1]["content"]
                assert isinstance(last_user, list) and any(b.get("type") == "image_url" for b in last_user), (
                    "Expected updated image_url in vision + json mode on turn 2!"
                )
                content = '{"name": "set_gripper", "arguments": {"state": "close"}}'
            return {
                "choices": [{"message": {"role": "assistant", "content": content}}],
                "usage": {"prompt_tokens": 800, "completion_tokens": 30},
            }, 0.0

        # Case D: Native-mode fallback when a local server returns JSON inside content text
        if model == "fallback-native-test":
            st = _extract_state_from_last_user_msg(payload)
            x, y, z = st["objects"]["red_cube"]
            return {
                "choices": [{
                    "message": {
                        "role": "assistant",
                        "content": f'{{"name": "pick", "arguments": {{"x": {x}, "y": {y}, "z": {z}}}}}',
                    }
                }],
                "usage": {"prompt_tokens": 210, "completion_tokens": 28},
            }, 0.0

        raise AssertionError(f"Unexpected mock payload for model={model}")

    class _FakeResp:
        status = 200

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

    base_url = "http://127.0.0.1:8080"
    with patch("urllib.request.urlopen", return_value=_FakeResp()):
        wait_for_server(base_url=base_url, timeout_s=2.0, poll_interval_s=0.05)

    with patch("agent._openai_compat_chat", side_effect=fake_openai_compat_chat):
        # 1. Native tool mode on Lift
        res_lift = run_episode(
            ExperimentConfig(
                env_name="Lift",
                obs_mode="text",
                control_mode="skills",
                model="local/dense-qwen3-vl-4b",
                base_url=base_url,
            ),
            seed=0,
        )
        assert res_lift.success and res_lift.turns == 1, f"Native Lift failed: {res_lift}"
        assert res_lift.llm_latency_s is not None and res_lift.tokens_per_s is not None
        assert res_lift.tool_mode == "native"
        assert recorded_requests[-1][0] == "http://127.0.0.1:8080/v1/chat/completions"

        # 2. JSON tool mode (auto-resolved from Inkling preset!) on Stack
        res_stack = run_episode(
            ExperimentConfig(
                env_name="Stack",
                obs_mode="text",
                control_mode="skills",
                model="local/looped-inkling2-mini",
                base_url=base_url,
            ),
            seed=0,
        )
        assert res_stack.success and res_stack.turns == 2, f"JSON Stack failed: {res_stack}"
        assert res_stack.tool_mode == "json"

        # 3. Vision + JSON mode sends updated frame on turn 2 (mock GL renderer for headless macOS sandboxes)
        class _DummyRenderer:
            def __init__(self, *args, **kwargs):
                pass

            def update_scene(self, *args, **kwargs):
                pass

            def render(self):
                return np.zeros((256, 256, 3), dtype=np.uint8)

            def close(self):
                pass

        with patch("harness.mujoco.Renderer", _DummyRenderer):
            res_vis = run_episode(
                ExperimentConfig(
                    env_name="Lift",
                    obs_mode="vision",
                    control_mode="direct",
                    model="local/vision-json-test",
                    tool_mode="json",
                    max_turns=2,
                    base_url=base_url,
                ),
                seed=0,
            )
        assert res_vis.turns == 2

        # 4. Native-mode JSON content fallback
        res_fb = run_episode(
            ExperimentConfig(
                env_name="Lift",
                obs_mode="text",
                control_mode="skills",
                model="local/fallback-native-test",
                tool_mode="native",
                base_url=base_url,
            ),
            seed=0,
        )
        assert res_fb.success and res_fb.turns == 1

        # 5. Benchmark resume + plotting on local results
        with tempfile.TemporaryDirectory() as tmpdir:
            out_json = Path(tmpdir) / "l4_test.json"
            calls_before = len(recorded_requests)
            first_run = run_sweep(
                envs=["Lift"],
                obs_modes=["text"],
                control_modes=["skills"],
                models=["local/dense-qwen3-vl-4b"],
                n_episodes=2,
                base_url=base_url,
                output_path=out_json,
                resume=True,
            )
            assert len(first_run) == 2 and all(r.success for r in first_run)
            calls_after_first = len(recorded_requests)
            assert calls_after_first == calls_before + 2

            second_run = run_sweep(
                envs=["Lift"],
                obs_modes=["text"],
                control_modes=["skills"],
                models=["local/dense-qwen3-vl-4b"],
                n_episodes=2,
                base_url=base_url,
                output_path=out_json,
                resume=True,
            )
            assert len(second_run) == 2
            assert len(recorded_requests) == calls_after_first, "Resume should skip cached episodes!"

            table = format_summary_table(second_run)
            assert "Avg LLM (s)" in table and "local/dense-qwen3-vl-4b" in table

            if plot_results is not None:
                records = plot_results.load_records([str(out_json)])
                plot_dir = Path(tmpdir) / "plots"
                plot_results.plot_abstraction_scaling(records, plot_dir / "abstraction_scaling.png")
                plot_results.plot_latency_vs_success(records, plot_dir / "latency_vs_success.png")
                assert (plot_dir / "abstraction_scaling.png").exists()
                assert (plot_dir / "latency_vs_success.png").exists()


def test_pick_place_can_and_nut_assembly_skills() -> None:
    # 1. PickPlaceCan 3-DOF skills
    h = RobotHarness(env_name="PickPlaceCan", render_obs=False, record_video=False)
    try:
        h.reset(seed=0)
        objs = h.get_text_state()["objects"]
        h.pick(*objs["can"])
        h.place(*objs["target_bin"])
        assert h.get_text_state()["success"], f"PickPlaceCan skills failed: {h.get_text_state()}"
    finally:
        h.close()

    # 2. NutAssemblyRound 4-DOF (xyz + yaw) skills with closed-loop post-grasp offset
    h = RobotHarness(env_name="NutAssemblyRound", render_obs=False, record_video=False)
    try:
        h.reset(seed=0)
        st0 = h.get_text_state()
        center = np.array(st0["objects"]["round_nut_center"])
        handle = np.array(st0["objects"]["round_nut_handle"])
        peg = np.array(st0["objects"]["round_peg"])
        yaw = float(np.arctan2(handle[1] - center[1], handle[0] - center[0]))
        h.pick(float(handle[0]), float(handle[1]), float(handle[2]), yaw=yaw)
        st1 = h.get_text_state()
        post_delta = np.array(st1["eef_pos"]) - np.array(st1["objects"]["round_nut_center"])
        h.place(float(peg[0] + post_delta[0]), float(peg[1] + post_delta[1]), float(peg[2]), yaw=yaw)
        assert h.get_text_state()["success"], f"NutAssemblyRound 4-DOF skills failed: {h.get_text_state()}"
    finally:
        h.close()


def test_rgbd_backprojection_and_vision_tools_loop() -> None:
    import mujoco

    h = RobotHarness(env_name="Stack", render_obs=False, record_video=False)
    try:
        h.reset(seed=0)
        m = h.env.sim.model._model
        d = h.env.sim.data._data
        cam_id = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_CAMERA, "agentview")
        cam_pos = d.cam_xpos[cam_id]
        cam_mat = d.cam_xmat[cam_id].reshape(3, 3)

        # Forward-project known cubeA position into synthetic 256x256 depth + seg image
        p_world = np.array(h.get_text_state()["objects"]["red_cube_A"], dtype=np.float64)
        p_cam = cam_mat.T @ (p_world - cam_pos)
        depth_val = -p_cam[2]
        f = 0.5 * 256 / np.tan(0.5 * np.deg2rad(float(m.cam_fovy[cam_id])))
        u = int(round(p_cam[0] * f / depth_val + 128.0 - 0.5))
        v = int(round(-p_cam[1] * f / depth_val + 128.0 - 0.5))

        geom_ids = h._resolve_target_geom_ids("red_cube_A")
        assert geom_ids, "Expected geom IDs for red_cube_A"
        seg = np.zeros((256, 256, 2), dtype=np.int32)
        depth = np.zeros((256, 256), dtype=np.float32)
        seg[v, u, 0] = geom_ids[0]
        seg[v, u, 1] = int(mujoco.mjtObj.mjOBJ_GEOM)
        depth[v, u] = depth_val

        est, n_pix = h._project_masked_depth_to_world(seg, depth, geom_ids, "agentview")
        assert est is not None and n_pix == 1
        err_m = float(np.linalg.norm(est - p_world))
        assert err_m < 0.005, f"Back-projection error too large: {err_m:.4f}m (est={est}, gt={p_world})"
    finally:
        h.close()

    # End-to-end vision_tools episode: Turn 1 calls get_object_position, Turn 2 calls pick
    class _DummyRenderer:
        def __init__(self, *args, **kwargs):
            pass

        def update_scene(self, *args, **kwargs):
            pass

        def render(self):
            return np.zeros((256, 256, 3), dtype=np.uint8)

        def close(self):
            pass

    def fake_vt_chat(url, api_key, payload, max_retries=4, base_delay_s=5.0, timeout_s=120.0):
        asst_turns = sum(1 for m in payload["messages"] if m["role"] == "assistant")
        if asst_turns == 0:
            return {
                "choices": [{
                    "message": {
                        "role": "assistant",
                        "content": None,
                        "tool_calls": [{
                            "id": "call_perc",
                            "type": "function",
                            "function": {"name": "get_object_position", "arguments": '{"object_name": "red_cube"}'},
                        }],
                    }
                }],
                "usage": {"prompt_tokens": 500, "completion_tokens": 20},
            }, 0.0
        tool_msg = [m for m in payload["messages"] if m["role"] == "tool"][-1]["content"]
        pos = json.loads(tool_msg)["position"]
        return {
            "choices": [{
                "message": {
                    "role": "assistant",
                    "content": None,
                    "tool_calls": [{
                        "id": "call_pick",
                        "type": "function",
                        "function": {"name": "pick", "arguments": json.dumps({"x": pos[0], "y": pos[1], "z": pos[2]})},
                    }],
                }
            }],
            "usage": {"prompt_tokens": 560, "completion_tokens": 25},
        }, 0.0

    def fake_get_obj_pos(self, object_name, camera="agentview"):
        return {
            "found": True,
            "object_name": "red_cube",
            "position": self.get_text_state()["objects"]["red_cube"],
            "camera": "agentview",
            "num_pixels": 42,
            "method": "rgbd_segmentation_backprojection",
        }

    with (
        patch("harness.mujoco.Renderer", _DummyRenderer),
        patch.object(RobotHarness, "get_object_position", fake_get_obj_pos),
        patch("agent._openai_compat_chat", side_effect=fake_vt_chat),
    ):
        res = run_episode(
            ExperimentConfig(
                env_name="Lift",
                obs_mode="vision_tools",
                control_mode="skills",
                model="local/dense-qwen3.8-27b",
                base_url="http://127.0.0.1:18080",
            ),
            seed=0,
        )
    assert res.success and res.turns == 2 and res.perception_calls == 1, f"vision_tools test failed: {res}"


def test_serve_local_presets() -> None:
    assert "looped-inkling2-mini" in LOCAL_MODEL_PRESETS
    assert "moe-gemma4-26b-a4b" in LOCAL_MODEL_PRESETS
    assert "dense-qwen3-vl-4b" in LOCAL_MODEL_PRESETS
    assert "hybrid-nemotron3-nano" in LOCAL_MODEL_PRESETS
    for pid, preset in LOCAL_MODEL_PRESETS.items():
        if preset.backend == "llama_server":
            cmd = build_llama_server_cmd(preset, enable_vision=False)
            assert "-hf" in cmd and preset.hf_repo in cmd and "--jinja" in cmd
            if preset.supports_vision:
                assert "--no-mmproj" in cmd


if __name__ == "__main__":
    for fn in (
        test_seeded_determinism,
        test_lift_pick_skill,
        test_stack_pick_and_place_skills,
        test_pick_place_can_and_nut_assembly_skills,
        test_rgbd_backprojection_and_vision_tools_loop,
        test_observation_and_token_helpers,
        test_json_tool_parser_and_url_helpers,
        test_local_server_end_to_end_and_resume,
        test_serve_local_presets,
    ):
        fn()
        print(f"PASS: {fn.__name__}")
    print("\nAll harness, local-server, resume, and preset tests passed!")
