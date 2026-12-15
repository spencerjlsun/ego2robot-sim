"""HTTPS transport for an OpenAI-compatible Responses endpoint.

All connection settings come from the process environment. The request is
sent to one host only. Redirects are returned as status codes to the caller.
"""
from http.client import HTTPSConnection
import json
import os
from urllib.parse import urlsplit


def _response(events):
    """Decode an SSE stream until the terminal Responses event."""
    pending = []
    for line in events:
        line = line.decode("utf-8").rstrip("\r\n")
        if line.startswith("data:"):
            pending.append(line[5:].lstrip(" "))
        if line or not pending:
            continue
        payload = "\n".join(pending)
        pending.clear()
        if payload == "[DONE]":
            break
        event = json.loads(payload)
        kind = event.get("type")
        if kind in ("response.completed", "response.incomplete", "response.failed"):
            return event["response"]
        if kind == "error":
            return {"status": "failed"}
    return {"status": "incomplete", "incomplete_details": {"reason": "interrupted"}}


def call(path, body, timeout):
    """Return a status and a parsed response object. No credentials are logged."""
    api_key = os.environ.get("OPENAI_API_KEY", "").strip()
    base = urlsplit(os.environ.get("ASTRA_BASE_URL", "").strip())
    if not api_key or not base.hostname:
        raise ValueError("Set OPENAI_API_KEY and ASTRA_BASE_URL before a live call")
    if (base.scheme != "https" or base.username is not None or base.password is not None
            or base.query or base.fragment):
        raise ValueError("Use an HTTPS origin or API base path without credentials or query parameters")
    if path != "/v1/responses":
        raise ValueError("Unexpected request path")
    prefix = base.path.rstrip("/")
    if prefix.endswith("/v1"):
        prefix = prefix[:-3]
    conn = HTTPSConnection(base.hostname, port=base.port, timeout=timeout)
    try:
        conn.request("POST", prefix + path, body=json.dumps(body, allow_nan=False).encode("utf-8"),
                     headers={"Content-Type": "application/json",
                              "Accept": "text/event-stream, application/json",
                              "Authorization": "Bearer " + api_key})
        reply = conn.getresponse()
        if reply.status != 200:
            return reply.status, {}
        if "application/json" in reply.getheader("Content-Type", "").lower():
            return 200, json.load(reply)
        return 200, _response(reply)
    finally:
        conn.close()
