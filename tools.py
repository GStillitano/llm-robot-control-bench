"""Tool declarations for each robot control abstraction level.

Control modes:
  - direct:  relative end-effector deltas (move_ee) + gripper
  - keypose: sparse absolute 3D target poses (move_to_pose) + gripper
  - skills:  high-level manipulation primitives (pick, place)
"""

from config import ControlMode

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
        "Move the robot end-effector directly to an absolute 3D keypose (x, y, z) in world coordinates (meters)."
    ),
    "parameters": {
        "type": "object",
        "properties": {
            "x": {"type": "number", "description": "Target X coordinate in meters."},
            "y": {"type": "number", "description": "Target Y coordinate in meters."},
            "z": {"type": "number", "description": "Target Z coordinate in meters (table surface is ~0.80)."},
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
        "Execute a high-level pick skill at object position (x, y, z): "
        "hover above target, open gripper, descend, close gripper, and lift."
    ),
    "parameters": {
        "type": "object",
        "properties": {
            "x": {"type": "number", "description": "Object X coordinate in meters."},
            "y": {"type": "number", "description": "Object Y coordinate in meters."},
            "z": {"type": "number", "description": "Object Z coordinate in meters."},
        },
        "required": ["x", "y", "z"],
    },
}

PLACE_TOOL = {
    "type": "function",
    "name": "place",
    "description": (
        "Execute a high-level place skill at target position (x, y, z): "
        "hover above target, descend to release height, open gripper, and retreat upward."
    ),
    "parameters": {
        "type": "object",
        "properties": {
            "x": {"type": "number", "description": "Target placement X coordinate in meters."},
            "y": {"type": "number", "description": "Target placement Y coordinate in meters."},
            "z": {"type": "number", "description": "Target placement Z coordinate in meters."},
        },
        "required": ["x", "y", "z"],
    },
}

TOOL_SETS: dict[ControlMode, list[dict]] = {
    "direct": [MOVE_EE_TOOL, SET_GRIPPER_TOOL],
    "keypose": [MOVE_TO_POSE_TOOL, SET_GRIPPER_TOOL],
    "skills": [PICK_TOOL, PLACE_TOOL],
}


def get_tools(control_mode: ControlMode) -> list[dict]:
    """Return the Gemini Interactions API tool declaration list for a given control mode."""
    return TOOL_SETS[control_mode]


def get_openai_tools(control_mode: ControlMode) -> list[dict]:
    """Return OpenAI Chat Completions compatible tool schemas (for Groq, OpenRouter, Ollama)."""
    return [
        {
            "type": "function",
            "function": {
                "name": t["name"],
                "description": t["description"],
                "parameters": t["parameters"],
            },
        }
        for t in TOOL_SETS[control_mode]
    ]
