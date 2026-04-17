"""Minimal OpenAI-compatible HTTP server.

Exposes /v1/completions and /v1/chat/completions endpoints.
Runs the engine synchronously in the same process — no background
workers, no ZMQ, no multiprocessing.

In full vLLM, this is a FastAPI app with async engine clients,
streaming SSE, and full OpenAI API compatibility. Here we implement
just enough to accept requests and return completions.
"""

from __future__ import annotations

import json
import uuid
from dataclasses import asdict, dataclass

from vllm.engine.engine import LLMEngine, RequestOutput
from vllm.sampling import SamplingParams

# TODO: replace with actual FastAPI/uvicorn when ready.
# For now this module defines the request/response schemas and
# a synchronous generate() function that the CLI can call.


@dataclass
class CompletionRequest:
    model: str
    prompt: str | list[int]
    max_tokens: int = 256
    temperature: float = 1.0
    top_p: float = 1.0
    top_k: int = -1
    stream: bool = False


@dataclass
class CompletionChoice:
    index: int
    text: str
    finish_reason: str | None


@dataclass
class CompletionResponse:
    id: str
    model: str
    choices: list[CompletionChoice]


def generate(engine: LLMEngine, request: CompletionRequest,
             tokenizer) -> CompletionResponse:
    """Synchronous generation — blocks until complete.

    Args:
        engine: the LLM engine
        request: completion request
        tokenizer: HF tokenizer for encoding prompt / decoding output
    """
    request_id = str(uuid.uuid4())

    if isinstance(request.prompt, str):
        prompt_ids = tokenizer.encode(request.prompt)
    else:
        prompt_ids = request.prompt

    params = SamplingParams(
        temperature=request.temperature,
        top_p=request.top_p,
        top_k=request.top_k,
        max_tokens=request.max_tokens,
    )

    engine.add_request(request_id, prompt_ids, params)
    outputs = engine.run_to_completion()

    # Find our request's output
    result = next(o for o in outputs if o.request_id == request_id)
    text = tokenizer.decode(result.output_token_ids, skip_special_tokens=True)

    return CompletionResponse(
        id=f"cmpl-{request_id[:8]}",
        model=request.model,
        choices=[
            CompletionChoice(
                index=0,
                text=text,
                finish_reason="stop" if result.finished else "length",
            )
        ],
    )


async def run_server(engine: LLMEngine, host: str = "0.0.0.0",
                     port: int = 8000) -> None:
    """Start the HTTP server.

    TODO: implement with FastAPI + uvicorn. Requires:
      - POST /v1/completions → calls generate()
      - POST /v1/chat/completions → applies chat template, calls generate()
      - GET /v1/models → returns model info
      - SSE streaming for stream=True
    """
    raise NotImplementedError(
        "HTTP server not yet implemented. Use the CLI entrypoint "
        "or call engine.add_request() + engine.step() directly."
    )
