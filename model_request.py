"""Build chat request fields for the selected thinking control."""

from pathlib import Path

DEFAULT_MODEL_TYPE = "qwen3.5"
MODEL_TYPES = (DEFAULT_MODEL_TYPE, "qwen3", "qwen3-instruct", "default")
QWEN3_CONTROL_FILE = Path(__file__).resolve().parent / "prompts" / "qwen3_no_think.txt"


def validate_model_type(model_type: str) -> None:
    if model_type not in MODEL_TYPES:
        raise ValueError(f"model_type must be one of {', '.join(MODEL_TYPES)}")


def non_thinking_request(prompt: str, model_type: str) -> dict:
    validate_model_type(model_type)
    if model_type == "qwen3":
        prompt += "\n" + QWEN3_CONTROL_FILE.read_text(encoding="utf-8").rstrip("\n")
    request = {"messages": [{"role": "user", "content": prompt}]}
    if model_type == DEFAULT_MODEL_TYPE:
        request["extra_body"] = {"chat_template_kwargs": {"enable_thinking": False}}
    return request
