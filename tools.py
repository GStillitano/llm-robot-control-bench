"""Tool declarations for each robot control abstraction level and optional perception harness.

Control modes:
  - direct:  relative end-effector deltas (move_ee) + gripper
  - keypose: sparse absolute 3D/4D target poses (move_to_pose) + gripper
  - skills:  high-level manipulation primitives (pick, place)

Observation modes with perception tools:
  - vision_tools: appends `get_object_position(object_name)` backed by calibrated RGB-D + segmentation.
"""

from config import ControlMode, ObsMode

MOVE_EE_TOOL = {
    "type": "function",
    "name": "move_ee",
    "description": (
        "Move the robot end-effector by a relative delta (dx, dy, dz) in meters. "
        "Each axis is clamped to [-0.15, 0.15]."
    ),
    "parameters": {
        "type": "object",
        "properties": {
            "dx": {"type": "number", "description": "Delta X in meters (+x toward front camera, -x away)."},
            "dy": {"type": "number", "description": "Delta Y in meters (+y right, -y left)."},
            "dz": {"type": "number", "description": "Delta Z in meters (+z up, -z down)."},
        },
        "required": ["dx", "dy", "dz"],
    },
}

MOVE_TO_POSE_TOOL = {
    "type": "function",
    "name": "move_to_pose",
    "description": (
        "Move the robot end-effector directly to an absolute 3D keypose (x, y, z) in world coordinates (meters), "
        "optionally rotating wrist yaw (radians around +z)."
    ),
    "parameters": {
        "type": "object",
        "properties": {
            "x": {"type": "number", "description": "Target X coordinate in meters."},
            "y": {"type": "number", "description": "Target Y coordinate in meters."},
            "z": {"type": "number", "description": "Target Z coordinate in meters (table surface is ~0.80)."},
            "yaw": {"type": "number", "description": "Optional wrist yaw angle in radians around +z."},
        },
        "required": ["x", "y", "z"],
    },
}

SET_GRIPPER_TOOL = {
    "type": "function",
    "name": "set_gripper",
    "description": "Open or close the parallel gripper.",
    "parameters": {
        "type": "object",
        "properties": {
            "state": {
                "type": "string",
                "enum": ["open", "close"],
                "description": "Target gripper state.",
            }
        },
        "required": ["state"],
    },
}

PICK_TOOL = {
    "type": "function",
    "name": "pick",
    "description": (
        "Execute a high-level pick skill at grasp position (x, y, z) with optional wrist yaw (radians): "
        "open gripper, hover above target, descend, close gripper, and lift."
    ),
    "parameters": {
        "type": "object",
        "properties": {
            "x": {"type": "number", "description": "Grasp X coordinate in meters."},
            "y": {"type": "number", "description": "Grasp Y coordinate in meters."},
            "z": {"type": "number", "description": "Grasp Z coordinate in meters."},
            "yaw": {"type": "number", "description": "Optional wrist yaw angle in radians around +z."},
        },
        "required": ["x", "y", "z"],
    },
}

PLACE_TOOL = {
    "type": "function",
    "name": "place",
    "description": (
        "Execute a high-level place skill at target position (x, y, z) with optional wrist yaw (radians): "
        "hover above target, descend to release height, open gripper, and retreat upward."
    ),
    "parameters": {
        "type": "object",
        "properties": {
            "x": {"type": "number", "description": "Target placement X coordinate in meters."},
            "y": {"type": "number", "description": "Target placement Y coordinate in meters."},
            "z": {"type": "number", "description": "Target placement Z coordinate in meters."},
            "yaw": {"type": "number", "description": "Optional wrist yaw angle in radians around +z."},
        },
        "required": ["x", "y", "z"],
    },
}

GET_OBJECT_POSITION_TOOL = {
    "type": "function",
    "name": "get_object_position",
    "description": (
        "Estimate the 3D world coordinates [x, y, z] (meters) of a named scene object or landmark "
        "using calibrated camera RGB-D depth and segmentation masks. Does not move the robot."
    ),
    "parameters": {
        "type": "object",
        "properties": {
            "object_name": {
                "type": "string",
                "description": "Name of the target object or landmark to localize.",
            }
        },
        "required": ["object_name"],
    },
}

TOOL_SETS: dict[ControlMode, list[dict]] = {
    "direct": [MOVE_EE_TOOL, SET_GRIPPER_TOOL],
    "keypose": [MOVE_TO_POSE_TOOL, SET_GRIPPER_TOOL],
    "skills": [PICK_TOOL, PLACE_TOOL],
}


def get_tools(control_mode: ControlMode, obs_mode: ObsMode = "text") -> list[dict]:
    """Return the Gemini Interactions API tool declaration list for a given control & obs mode."""
    tools = list(TOOL_SETS[control_mode])
    if obs_mode == "vision_tools":
        tools.append(GET_OBJECT_POSITION_TOOL)
    return tools


def get_openai_tools(control_mode: ControlMode, obs_mode: ObsMode = "text") -> list[dict]:
    """Return OpenAI Chat Completions compatible tool schemas (for Groq, OpenRouter, Ollama, local, vLLM)."""
    return [
        {
            "type": "function",
            "function": {
                "name": t["name"],
                "description": t["description"],
                "parameters": t["parameters"],
            },
        }
        for t in get_tools(control_mode, obs_mode=obs_mode)
    ]
