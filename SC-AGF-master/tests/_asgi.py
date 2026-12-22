"""Minimal stdlib ASGI client for end-to-end FastAPI testing without requiring httpx."""
from __future__ import annotations

import asyncio
import json
from dataclasses import dataclass
from typing import Any
from urllib.parse import urlsplit


@dataclass
class ASGIResponse:
    status_code: int
    headers: dict[str, str]
    body: bytes

    def json(self) -> Any:
        return json.loads(self.body.decode("utf-8"))

    @property
    def text(self) -> str:
        return self.body.decode("utf-8")


class ASGITestClient:
    def __init__(self, app: Any) -> None:
        self.app = app
        self.cookies: dict[str, str] = {}
        self._runner = asyncio.Runner()

    def __enter__(self) -> "ASGITestClient":
        self._runner.__enter__()
        self._runner.run(self._startup())
        return self

    def __exit__(self, *args: Any) -> None:
        try:
            self._runner.run(self._shutdown())
        finally:
            self._runner.__exit__(*args)

    async def _startup(self) -> None:
        self._lifespan_in: asyncio.Queue[dict[str, Any]] = asyncio.Queue()
        self._lifespan_out: asyncio.Queue[dict[str, Any]] = asyncio.Queue()
        scope = {"type": "lifespan", "asgi": {"version": "3.0"}}
        self._lifespan_task = asyncio.create_task(
            self.app(scope, self._lifespan_in.get, self._lifespan_out.put)
        )
        await self._lifespan_in.put({"type": "lifespan.startup"})
        msg = await self._lifespan_out.get()
        if msg["type"] != "lifespan.startup.complete":
            raise RuntimeError(f"Lifespan startup failed: {msg}")

    async def _shutdown(self) -> None:
        await self._lifespan_in.put({"type": "lifespan.shutdown"})
        await self._lifespan_out.get()
        await self._lifespan_task

    def request(
        self,
        method: str,
        url: str,
        *,
        json_body: Any = None,
        headers: dict[str, str] | None = None,
        client_host: str = "127.0.0.1",
    ) -> ASGIResponse:
        return self._runner.run(
            self._arequest(method, url, json_body=json_body, headers=headers, client_host=client_host)
        )

    async def _arequest(
        self,
        method: str,
        url: str,
        *,
        json_body: Any = None,
        headers: dict[str, str] | None = None,
        client_host: str = "127.0.0.1",
    ) -> ASGIResponse:
        parsed = urlsplit(url)
        raw_headers: list[tuple[bytes, bytes]] = []
        req_headers = {k.lower(): v for k, v in (headers or {}).items()}
        body_bytes = b""
        if json_body is not None:
            body_bytes = json.dumps(json_body).encode("utf-8")
            req_headers.setdefault("content-type", "application/json")
        if self.cookies:
            cookie_hdr = "; ".join(f"{k}={v}" for k, v in self.cookies.items())
            req_headers["cookie"] = cookie_hdr
        for k, v in req_headers.items():
            raw_headers.append((k.encode("latin-1"), v.encode("latin-1")))

        scope = {
            "type": "http",
            "asgi": {"version": "3.0"},
            "http_version": "1.1",
            "method": method.upper(),
            "scheme": "http",
            "path": parsed.path or "/",
            "raw_path": (parsed.path or "/").encode("ascii"),
            "query_string": parsed.query.encode("ascii"),
            "root_path": "",
            "headers": raw_headers,
            "client": (client_host, 12345),
            "server": ("testserver", 80),
        }

        sent = False
        status = 500
        resp_headers: dict[str, str] = {}
        chunks: list[bytes] = []

        async def receive() -> dict[str, Any]:
            nonlocal sent
            if not sent:
                sent = True
                return {"type": "http.request", "body": body_bytes, "more_body": False}
            return {"type": "http.disconnect"}

        async def send(message: dict[str, Any]) -> None:
            nonlocal status
            if message["type"] == "http.response.start":
                status = int(message["status"])
                for hk, hv in message.get("headers", []):
                    k = hk.decode("latin-1").lower()
                    v = hv.decode("latin-1")
                    if k == "set-cookie":
                        pair = v.split(";", 1)[0]
                        if "=" in pair:
                            ck, cv = pair.split("=", 1)
                            if cv == "" or "max-age=0" in v.lower():
                                self.cookies.pop(ck.strip(), None)
                            else:
                                self.cookies[ck.strip()] = cv.strip()
                    resp_headers[k] = v
            elif message["type"] == "http.response.body":
                chunks.append(message.get("body", b""))

        await self.app(scope, receive, send)
        return ASGIResponse(status_code=status, headers=resp_headers, body=b"".join(chunks))

    def get(self, url: str, **kw: Any) -> ASGIResponse:
        return self.request("GET", url, **kw)

    def post(self, url: str, json: Any = None, **kw: Any) -> ASGIResponse:
        return self.request("POST", url, json_body=json, **kw)

    def delete(self, url: str, **kw: Any) -> ASGIResponse:
        return self.request("DELETE", url, **kw)
