"""HTTP layer. Run with: uvicorn gateway.app:app --port 8000"""
import hmac
import math
import os
from contextlib import asynccontextmanager

import httpx
from fastapi import Depends, FastAPI, HTTPException, Request
from fastapi.responses import JSONResponse, Response, StreamingResponse

from .config import Config, load_config
from .core import Gateway, GatewayError, UpstreamRejected
from .router import UnknownModel


def error(status: int, message: str, headers: dict | None = None) -> JSONResponse:
    body = {"error": {"message": message, "type": "gateway_error"}}
    return JSONResponse(body, status_code=status, headers=headers)


def create_app(config: Config | None = None, transport: httpx.AsyncBaseTransport | None = None) -> FastAPI:
    config = config or load_config(os.environ.get("GATEWAY_CONFIG", "gateway.toml"))

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        async with httpx.AsyncClient(transport=transport) as client:
            app.state.gateway = Gateway(config, client)
            yield

    app = FastAPI(title="LLM Gateway", lifespan=lifespan)

    def require_key(request: Request):
        if config.api_key:
            sent = request.headers.get("authorization", "").removeprefix("Bearer ")
            if not hmac.compare_digest(sent.encode(), config.api_key.encode()):
                raise HTTPException(401, "Invalid gateway API key")

    @app.exception_handler(HTTPException)
    async def http_error(_, exc: HTTPException):
        return error(exc.status_code, str(exc.detail))

    @app.exception_handler(GatewayError)
    async def gateway_error(_, exc: GatewayError):
        headers = {"Retry-After": str(math.ceil(exc.retry_after))} if exc.retry_after else None
        return error(exc.status, exc.message, headers)

    @app.exception_handler(UpstreamRejected)
    async def rejected(_, exc: UpstreamRejected):
        return Response(exc.body, exc.status, media_type=exc.content_type)

    @app.exception_handler(UnknownModel)
    async def unknown_model(_, exc: UnknownModel):
        names = ", ".join(["auto", *config.routes])
        return error(404, f"Unknown model '{exc}'. Use {names} or provider/model.")

    @app.get("/health")
    async def health():
        return {"status": "ok"}

    @app.get("/v1/models", dependencies=[Depends(require_key)])
    async def models():
        names = ["auto", *config.routes]
        return {"object": "list", "data": [{"id": n, "object": "model", "owned_by": "gateway"} for n in names]}

    @app.get("/stats", dependencies=[Depends(require_key)])
    async def stats(request: Request):
        gw: Gateway = request.app.state.gateway
        names = ("requests", "cache_hits", "failovers", "upstream_errors")
        return {
            **{n: gw.stats[n] for n in names},
            "cache_entries": len(gw.cache),
            "breakers": {str(t): b.state for t, b in gw.breakers.items()},
        }

    @app.post("/v1/chat/completions", dependencies=[Depends(require_key)])
    async def chat(request: Request):
        gw: Gateway = request.app.state.gateway
        try:
            body = await request.json()
        except ValueError:
            raise HTTPException(400, "Body must be valid JSON")
        if not isinstance(body, dict) or not isinstance(body.get("messages"), list) or not body["messages"]:
            raise HTTPException(400, "'messages' must be a non-empty list")
        body.setdefault("model", "auto")
        if not isinstance(body["model"], str):
            raise HTTPException(400, "'model' must be a string")
        if body.get("stream"):
            served_by, chunks = await gw.stream(body)
            return StreamingResponse(chunks, media_type="text/event-stream", headers={"X-Served-By": served_by})
        use_cache = "no-store" not in request.headers.get("cache-control", "")
        data, served_by, cache = await gw.complete(body, use_cache)
        return JSONResponse(data, headers={"X-Served-By": served_by, "X-Cache": cache})

    return app


def __getattr__(name: str):
    # Build the app only when a server asks for it, so importing this module needs no config file.
    if name == "app":
        return create_app()
    raise AttributeError(name)
