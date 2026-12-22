import json
import os
from dataclasses import dataclass
from urllib.error import HTTPError, URLError
from urllib.parse import urlsplit
from urllib.request import HTTPRedirectHandler, Request, build_opener

CONNECTION_FIELDS = {"api_key", "authorization", "base_url", "access_token"}
MODES = ("rules", "planner", "planner+reviewer", "adaptive")


class ModelFailure(RuntimeError):
    def __init__(self, reason: str, *, attempted=True):
        super().__init__(reason)
        self.reason = reason
        self.attempted = attempted


@dataclass(frozen=True)
class ModelReply:
    content: str
    usage: dict[str, int]


def model_settings(mode="rules", base_url=None, planner_model=None, reviewer_model=None,
                   timeout=20.0, planner_calls=4, reviewer_calls=4, max_tokens=512, reasoning_effort=None,
                   json_schema=False):
    url = base_url or ((os.getenv("KERNALAGENT_BASE_URL") or os.getenv("BASE_URL", "")) if mode != "rules" else "")
    parsed = urlsplit(url)
    if url and (parsed.scheme not in ("http", "https") or not parsed.hostname or parsed.username or parsed.password
                or parsed.query or parsed.fragment):
        raise ValueError("base_url must be an HTTP(S) base without credentials, query or fragment")
    if mode not in MODES or not 0 < timeout <= 120 or min(planner_calls, reviewer_calls) < 0 or max_tokens < 1:
        raise ValueError("invalid model mode or limits")
    return {
        "mode": mode, "base_url": url.rstrip("/"), "timeout": timeout, "max_tokens": max_tokens,
        "planner_model": planner_model or os.getenv("KERNALAGENT_PLANNER_MODEL") or os.getenv("MODEL", ""),
        "reviewer_model": reviewer_model or os.getenv("KERNALAGENT_REVIEWER_MODEL", ""),
        "planner_calls": planner_calls, "reviewer_calls": reviewer_calls,
        "reasoning_effort": (reasoning_effort or os.getenv("KERNALAGENT_REASONING_EFFORT", "")) if mode != "rules" else "",
        "json_schema": json_schema,
    }


class NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


def decision_schema(role: str, payload: dict) -> dict:
    allowed = [item for item in payload["legal_actions"] if item["claims"]]
    fields = {
        "action_id": {"type": "string", "enum": [item["action_id"] for item in allowed]},
        "reason_code": {"type": "string", "enum": sorted({claim["reason_code"] for item in allowed for claim in item["claims"]})},
        "fact_ids": {"type": "array", "items": {"type": "string", "enum": list(payload["facts"])},
                     "minItems": 1, "maxItems": 5},
    }
    if role == "reviewer":
        verdicts = ["accept", "request_more_evidence", "insufficient_evidence"]
        if "sdpa_backends" in payload:
            verdicts.append("finish_with_evidence")
        fields = {
            "verdict": {"type": "string", "enum": verdicts},
            **fields,
        }
    return {"type": "json_schema", "json_schema": {"name": f"{role}_decision", "strict": True, "schema": {
        "type": "object", "properties": fields, "required": list(fields), "additionalProperties": False,
    }}}


class ChatBackend:
    source = "real_api"

    def complete(self, role: str, settings: dict, prompt: str, payload: dict) -> ModelReply:
        model = settings[f"{role}_model"]
        base_url = settings["base_url"]
        parsed = urlsplit(base_url)
        loopback = parsed.hostname in {"localhost", "127.0.0.1", "::1"}
        key = os.getenv("KERNALAGENT_API_KEY") or (os.getenv("API_KEY") if not loopback else None)
        if not base_url or not model or (not loopback and not key):
            raise ModelFailure("api_configuration_missing", attempted=False)
        http_gateway = os.getenv("KERNALAGENT_HTTP_GATEWAY_HOST", "").strip().lower()
        allowed_http_gateway = parsed.scheme == "http" and parsed.hostname == http_gateway
        if parsed.scheme != "https" and not loopback and not allowed_http_gateway:
            raise ModelFailure("remote_api_requires_https_for_credentials", attempted=False)
        url = base_url if base_url.endswith("/chat/completions") else f"{base_url}/chat/completions"
        body = {
            "model": model, "max_tokens": settings["max_tokens"], "stream": False,
            "response_format": {"type": "json_object"},
            "messages": [{"role": "system", "content": prompt},
                         {"role": "user", "content": json.dumps(payload, ensure_ascii=False, allow_nan=False)}],
        }
        if settings.get("reasoning_effort"):
            body["reasoning_effort"] = settings["reasoning_effort"]
        if settings.get("json_schema"):
            body["response_format"] = decision_schema(role, payload)
        headers = {"Content-Type": "application/json", "Accept": "application/json"}
        if key:
            headers["Authorization"] = f"Bearer {key}"
        request = Request(url, data=json.dumps(body).encode("utf-8"), headers=headers)
        try:
            with build_opener(NoRedirect()).open(request, timeout=settings["timeout"]) as response:
                data = json.loads(response.read(1024 * 1024 + 1))
        except HTTPError as error:
            error.close()
            raise ModelFailure(f"http_{error.code}") from None
        except URLError as error:
            reason = "timeout" if isinstance(error.reason, TimeoutError) else "api_connection_error"
            raise ModelFailure(reason) from None
        except TimeoutError:
            raise ModelFailure("timeout") from None
        except (OSError, ValueError):
            raise ModelFailure("invalid_api_response") from None
        try:
            content = data["choices"][0]["message"]["content"]
            usage = data.get("usage") or {}
            if not isinstance(content, str) or not isinstance(usage, dict):
                raise ValueError
        except (KeyError, IndexError, TypeError, ValueError):
            raise ModelFailure("invalid_api_response") from None
        tokens = {name: usage[name] for name in ("prompt_tokens", "completion_tokens", "total_tokens")
                  if type(usage.get(name)) is int and usage[name] >= 0}
        return ModelReply(content, tokens)
