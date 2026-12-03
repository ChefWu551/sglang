# SPDX-License-Identifier: Apache-2.0
"""Lower OpenAI chat messages to SenseNova's native visual-Q&A contract.

Keep this module independent of model/runtime imports so request validation can
run before work is submitted to an accelerator worker.
"""

import math

VQA_EXTRA_KEY = "sensenova_u1_vqa"
_SUPPORTED_FIELDS = {
    "messages",
    "model",
    "user",
    "n",
    "stream",
    "max_tokens",
    "max_completion_tokens",
    "temperature",
    "top_p",
    "top_k",
    "repetition_penalty",
    "seed",
    "stop",
    "response_format",
}
_CONTROL_TOKENS = (
    "<image>",
    "<img>",
    "</img>",
    "<IMG_CONTEXT>",
    "<|im_start|>",
    "<|im_end|>",
)


def lower_vqa_sampling_kwargs(payload: dict, sp_degree: int | None) -> dict:
    request = lower_vqa_request(payload)
    if (sp_degree or 1) > 1:
        raise ValueError("SenseNova visual Q&A currently requires sp_degree=1")
    return {
        "prompt": request["question"],
        "vqa_request": request,
        "seed": request["seed"],
        "guidance_scale": 1.0,
    }


def _number(value, name, minimum, maximum=None):
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a number")
    if (
        not math.isfinite(value)
        or value < minimum
        or (maximum is not None and value > maximum)
    ):
        raise ValueError(f"Invalid {name}: {value}")
    return value


def _integer(value, name, minimum):
    if type(value) is not int or value < minimum:
        raise ValueError(f"{name} must be an integer >= {minimum}")
    return value


def lower_vqa_request(payload: dict) -> dict:
    unsupported = set(payload) - _SUPPORTED_FIELDS
    if unsupported:
        raise ValueError(
            "SenseNova visual Q&A does not support: " + ", ".join(sorted(unsupported))
        )
    if payload.get("stream", False) is not False:
        raise ValueError("SenseNova visual Q&A currently requires stream=false")
    if type(payload.get("n", 1)) is not int or payload.get("n", 1) != 1:
        raise ValueError("SenseNova visual Q&A currently requires n=1")
    if payload.get("response_format") not in (None, {"type": "text"}):
        raise ValueError("SenseNova visual Q&A only supports text responses")

    messages = payload.get("messages")
    if not isinstance(messages, list) or not messages:
        raise ValueError("messages must be a non-empty list")
    system = None
    turns = []
    images = []
    for index, message in enumerate(messages):
        if not isinstance(message, dict):
            raise ValueError("Each message must be an object")
        if set(message) - {"role", "content"}:
            raise ValueError("SenseNova messages only support role and content")
        role = message.get("role")
        if role == "system":
            if index != 0:
                raise ValueError("Only one initial system message is supported")
        elif role != ("user" if len(turns) % 2 == 0 else "assistant"):
            raise ValueError("Messages must alternate user/assistant and end with user")
        content = message.get("content")
        parts = (
            [{"type": "text", "text": content}] if isinstance(content, str) else content
        )
        if not isinstance(parts, list) or not parts:
            raise ValueError("Message content must be text or a non-empty content list")
        chunks = []
        for part in parts:
            if not isinstance(part, dict):
                raise ValueError("Content parts must be objects")
            if part.get("type") == "text":
                text = part.get("text")
                if not isinstance(text, str):
                    raise ValueError("Text content must be a string")
                if any(token in text for token in _CONTROL_TOKENS):
                    raise ValueError(
                        "Literal image/chat control tokens are not supported"
                    )
                chunks.append(text)
            elif part.get("type") == "image_url" and role == "user":
                image = part.get("image_url")
                if not isinstance(image, dict) or not isinstance(image.get("url"), str):
                    raise ValueError("image_url requires a URL string")
                if image.get("detail", "auto") != "auto":
                    raise ValueError(
                        "SenseNova uses native image preprocessing; only detail=auto is supported"
                    )
                url = image["url"]
                if not url.startswith(("https://", "http://", "data:image/")):
                    raise ValueError("image_url must be HTTP(S) or an image data URL")
                images.append(url)
                chunks.append("<image>")
            else:
                raise ValueError("Only text and user image_url content are supported")
        text = "\n".join(chunks)
        if role == "system":
            system = text
        else:
            turns.append(text)
    if not turns or len(turns) % 2 != 1:
        raise ValueError("Messages must end with a user message")
    if not images:
        raise ValueError("SenseNova visual Q&A requires at least one image")

    # Match SGLang's precedence, using the official VQA limit when omitted.
    for name in ("max_tokens", "max_completion_tokens"):
        if payload.get(name) is not None:
            _integer(payload[name], name, 1)
    limit = payload.get("max_completion_tokens") or payload.get("max_tokens") or 1024
    temperature = payload.get("temperature")
    top_p = payload.get("top_p")
    top_k = payload.get("top_k")
    if temperature is not None:
        _number(temperature, "temperature", 0, 2)
    if top_p is not None:
        _number(top_p, "top_p", 0, 1)
        if top_p == 0:
            raise ValueError("top_p must be > 0")
    if top_k is not None and (type(top_k) is not int or top_k == 0 or top_k < -1):
        raise ValueError("top_k must be -1 (disabled) or a positive integer")
    do_sample = temperature != 0 and any(
        value is not None for value in (temperature, top_p, top_k)
    )
    config = {"max_new_tokens": limit, "do_sample": do_sample}
    if do_sample:
        config.update(
            temperature=0.7 if temperature is None else temperature,
            top_p=0.9 if top_p is None else top_p,
        )
        if top_k is not None:
            config["top_k"] = 0 if top_k == -1 else top_k
    if payload.get("repetition_penalty") is not None:
        penalty = _number(payload["repetition_penalty"], "repetition_penalty", 0)
        if penalty == 0:
            raise ValueError("repetition_penalty must be > 0")
        config["repetition_penalty"] = penalty
    stop = payload.get("stop")
    if stop is not None:
        stop = [stop] if isinstance(stop, str) else stop
        if not isinstance(stop, list) or any(
            not isinstance(s, str) or not s for s in stop
        ):
            raise ValueError("stop must contain non-empty strings")
        if stop:
            config["stop_strings"] = stop
    seed = payload.get("seed")
    if seed is not None:
        _integer(seed, "seed", 0)
    return {
        "question": turns[-1],
        "history": list(zip(turns[:-1:2], turns[1::2])),
        "images": images,
        "system_message": system,
        "generation_config": config,
        "seed": seed,
    }
