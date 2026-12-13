"""Streaming ASGI request-body bound for multipart prediction uploads."""

from __future__ import annotations

import json
from typing import Any


class RequestBodyLimitMiddleware:
    def __init__(
        self,
        app,
        *,
        max_bytes: int,
        protected_paths: tuple[str, ...] = (
            "/api/v1/predict",
            "/api/v1/predict/batch",
        ),
    ) -> None:
        self.app = app
        self.max_bytes = max_bytes
        self.protected_paths = protected_paths

    async def __call__(self, scope: dict[str, Any], receive, send) -> None:
        if (
            scope.get("type") != "http"
            or scope.get("method") != "POST"
            or scope.get("path") not in self.protected_paths
        ):
            await self.app(scope, receive, send)
            return

        headers = dict(scope.get("headers", ()))
        content_length = headers.get(b"content-length")
        if content_length is not None:
            try:
                if int(content_length) > self.max_bytes:
                    await self._reject(send)
                    return
            except ValueError:
                await self._reject(send)
                return

        consumed = 0

        async def limited_receive():
            nonlocal consumed
            message = await receive()
            if message.get("type") == "http.request":
                consumed += len(message.get("body", b""))
                if consumed > self.max_bytes:
                    raise _RequestTooLarge
            return message

        try:
            await self.app(scope, limited_receive, send)
        except _RequestTooLarge:
            await self._reject(send)

    async def _reject(self, send) -> None:
        payload = json.dumps(
            {
                "error": "request_too_large",
                "message": "Request body exceeds the configured upload limit",
                "request_id": None,
                "prediction_id": None,
            }
        ).encode("utf-8")
        await send(
            {
                "type": "http.response.start",
                "status": 413,
                "headers": [
                    (b"content-type", b"application/json"),
                    (b"content-length", str(len(payload)).encode("ascii")),
                ],
            }
        )
        await send({"type": "http.response.body", "body": payload})


class _RequestTooLarge(Exception):
    pass
