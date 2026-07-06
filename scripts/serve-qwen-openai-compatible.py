#!/usr/bin/env python3
"""Minimal OpenAI-compatible chat server for local Qwen models.

This is intentionally small and only implements the subset PilotDeck needs:
POST /v1/chat/completions with streaming and non-streaming text responses.
"""

from __future__ import annotations

import argparse
import json
import time
import uuid
from threading import Thread
from typing import Any

import torch
import uvicorn
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import JSONResponse, StreamingResponse
from pydantic import BaseModel, Field
from transformers import AutoModelForCausalLM, AutoTokenizer, TextIteratorStreamer


class ChatMessage(BaseModel):
    role: str
    content: Any = ""


class ChatCompletionRequest(BaseModel):
    model: str
    messages: list[ChatMessage]
    max_tokens: int | None = Field(default=512)
    temperature: float | None = Field(default=0.0)
    top_p: float | None = Field(default=1.0)
    stream: bool | None = Field(default=False)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="Qwen/Qwen2.5-7B-Instruct")
    parser.add_argument("--served-model-name", default=None)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--dtype", default="auto", choices=["auto", "float16", "bfloat16", "float32"])
    parser.add_argument("--max-new-tokens", type=int, default=4096)
    return parser.parse_args()


def message_content_to_text(content: Any) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: list[str] = []
        for item in content:
            if isinstance(item, dict):
                if item.get("type") == "text" and isinstance(item.get("text"), str):
                    parts.append(item["text"])
                elif isinstance(item.get("content"), str):
                    parts.append(item["content"])
        return "\n".join(parts)
    return str(content)


def build_prompt(tokenizer: Any, messages: list[ChatMessage]) -> str:
    normalized = [
        {"role": message.role, "content": message_content_to_text(message.content)}
        for message in messages
    ]
    if hasattr(tokenizer, "apply_chat_template") and tokenizer.chat_template:
        return tokenizer.apply_chat_template(
            normalized,
            tokenize=False,
            add_generation_prompt=True,
        )
    return "\n".join(f"{item['role']}: {item['content']}" for item in normalized) + "\nassistant:"


def chunk(model: str, content: str, finish_reason: str | None = None) -> dict[str, Any]:
    return {
        "id": f"chatcmpl-{uuid.uuid4().hex[:16]}",
        "object": "chat.completion.chunk",
        "created": int(time.time()),
        "model": model,
        "choices": [{
            "index": 0,
            "delta": {"content": content} if content else {},
            "finish_reason": finish_reason,
        }],
    }


def generated_ended_with_eos(generated: torch.Tensor, eos_token_id: int | list[int] | None) -> bool:
    if eos_token_id is None or generated.numel() == 0:
        return False
    eos_ids = eos_token_id if isinstance(eos_token_id, list) else [eos_token_id]
    return int(generated[-1].item()) in set(int(token_id) for token_id in eos_ids)


def main() -> None:
    args = parse_args()
    served_model = args.served_model_name or args.model

    dtype: str | torch.dtype
    if args.dtype == "auto":
        dtype = "auto"
    elif args.dtype == "float16":
        dtype = torch.float16
    elif args.dtype == "bfloat16":
        dtype = torch.bfloat16
    else:
        dtype = torch.float32

    print(f"[local-qwen] loading tokenizer: {args.model}", flush=True)
    tokenizer = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)
    print(f"[local-qwen] loading model: {args.model}", flush=True)
    model = AutoModelForCausalLM.from_pretrained(
        args.model,
        torch_dtype=dtype,
        device_map=args.device,
        trust_remote_code=True,
    )
    model.eval()
    eos_token_id = model.generation_config.eos_token_id or tokenizer.eos_token_id
    pad_token_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else eos_token_id
    print(
        "[local-qwen] tokenizer "
        f"chat_template={bool(getattr(tokenizer, 'chat_template', None))} "
        f"eos_token_id={eos_token_id} pad_token_id={pad_token_id}",
        flush=True,
    )
    print(f"[local-qwen] ready: {served_model} on {args.host}:{args.port}", flush=True)

    app = FastAPI()

    @app.get("/v1/models")
    async def models() -> JSONResponse:
        return JSONResponse({
            "object": "list",
            "data": [{"id": served_model, "object": "model", "owned_by": "local"}],
        })

    @app.post("/v1/chat/completions")
    async def chat_completions(request: ChatCompletionRequest, raw_request: Request) -> Any:
        if request.model != served_model:
            raise HTTPException(status_code=404, detail=f"Unknown model: {request.model}")

        prompt = build_prompt(tokenizer, request.messages)
        inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
        max_new_tokens = min(request.max_tokens or 512, args.max_new_tokens)
        do_sample = bool(request.temperature and request.temperature > 0)
        generation_kwargs = {
            **inputs,
            "max_new_tokens": max_new_tokens,
            "do_sample": do_sample,
            "temperature": request.temperature if do_sample else None,
            "top_p": request.top_p if do_sample else None,
            "eos_token_id": eos_token_id,
            "pad_token_id": pad_token_id,
        }
        generation_kwargs = {k: v for k, v in generation_kwargs.items() if v is not None}

        if request.stream:
            streamer = TextIteratorStreamer(tokenizer, skip_prompt=True, skip_special_tokens=True)
            thread = Thread(target=model.generate, kwargs={**generation_kwargs, "streamer": streamer})
            thread.start()

            def event_stream():
                for text in streamer:
                    if text:
                        yield f"data: {json.dumps(chunk(served_model, text), ensure_ascii=False)}\n\n"
                thread.join()
                yield f"data: {json.dumps(chunk(served_model, '', 'stop'), ensure_ascii=False)}\n\n"
                yield "data: [DONE]\n\n"

            return StreamingResponse(event_stream(), media_type="text/event-stream")

        with torch.inference_mode():
            output = model.generate(**generation_kwargs)
        generated = output[0][inputs["input_ids"].shape[-1]:]
        text = tokenizer.decode(generated, skip_special_tokens=True)
        finish_reason = (
            "length"
            if generated.shape[-1] >= max_new_tokens and not generated_ended_with_eos(generated, eos_token_id)
            else "stop"
        )
        return JSONResponse({
            "id": f"chatcmpl-{uuid.uuid4().hex[:16]}",
            "object": "chat.completion",
            "created": int(time.time()),
            "model": served_model,
            "choices": [{
                "index": 0,
                "message": {"role": "assistant", "content": text},
                "finish_reason": finish_reason,
            }],
            "usage": {
                "prompt_tokens": int(inputs["input_ids"].shape[-1]),
                "completion_tokens": int(generated.shape[-1]),
                "total_tokens": int(inputs["input_ids"].shape[-1] + generated.shape[-1]),
            },
        })

    uvicorn.run(app, host=args.host, port=args.port, log_level="info")


if __name__ == "__main__":
    main()
