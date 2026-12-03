# SPDX-License-Identifier: Apache-2.0
"""OpenAI-compatible visual chat for native multimodal generation models."""

import json
import time

from fastapi import APIRouter, HTTPException, Request

from sglang.multimodal_gen.configs.sample.sampling_params import generate_request_id
from sglang.multimodal_gen.runtime.entrypoints.openai.utils import (
    build_sampling_params,
    resolve_sampling_params_cls,
)
from sglang.multimodal_gen.runtime.entrypoints.utils import prepare_request
from sglang.multimodal_gen.runtime.scheduler_client import async_scheduler_client
from sglang.srt.entrypoints.openai.protocol import (
    ChatCompletionRequest,
    ChatCompletionResponse,
)
from sglang.srt.observability.trace import extract_trace_headers

router = APIRouter(prefix="/v1/chat", tags=["chat"])


@router.post("/completions", response_model=ChatCompletionResponse)
async def chat_completions(request: ChatCompletionRequest, raw_request: Request):
    server_args = raw_request.app.state.server_args
    sampling_cls = resolve_sampling_params_cls(server_args)
    lower_chat_request = getattr(sampling_cls, "lower_chat_request", None)
    if lower_chat_request is None:
        raise HTTPException(
            400, "This generation pipeline does not support visual chat"
        )
    # Keep unrecognized fields visible to model-owned validation, rather than
    # silently dropping them through the shared OpenAI schema's extra policy.
    # Shared schema validators mutate FastAPI's cached JSON (for example by
    # inserting tool_choice="none"). Read the original bytes so only options
    # actually supplied by the caller reach model-owned validation.
    payload = json.loads(await raw_request.body())
    try:
        model_kwargs = lower_chat_request(payload, server_args)
    except ValueError as exc:
        raise HTTPException(400, str(exc)) from exc
    model_name = payload.get("model") or server_args.model_path
    served_name = getattr(server_args, "served_model_name", None)
    if model_name not in (server_args.model_path, served_name):
        raise HTTPException(404, f"Model {model_name!r} is not served by this instance")

    request_id = generate_request_id()
    sampling = build_sampling_params(
        request_id,
        save_output=False,
        **model_kwargs,
    )
    batch = prepare_request(
        server_args,
        sampling,
        external_trace_header=extract_trace_headers(raw_request.headers),
    )
    result = await async_scheduler_client.forward(batch)
    if result.error:
        raise HTTPException(500, result.error)
    if result.chat_output is None:
        raise HTTPException(500, "The worker returned no visual chat result")
    return {
        "id": f"chatcmpl-{request_id}",
        "object": "chat.completion",
        "created": int(time.time()),
        "model": model_name,
        "choices": [
            {
                "index": 0,
                "message": {"role": "assistant", "content": result.chat_output["text"]},
                "finish_reason": result.chat_output["finish_reason"],
            }
        ],
        "usage": result.usage,
    }
