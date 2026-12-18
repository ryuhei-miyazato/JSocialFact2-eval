#!/usr/bin/env python3
"""Azure OpenAI v1 Responses API runtime helpers.

This project intentionally uses Azure OpenAI only. Secrets/configuration may be
provided directly through environment variables or, preferably on Slurm, by
files under an environment-controlled config directory.

The helpers in this module also normalize Azure content-filter events so the
benchmark can record judge coverage instead of aborting an entire Slurm job on
one blocked prompt.
"""
from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any
from urllib.parse import urlparse


def _read_value(value_env: str, file_env: str) -> tuple[str, str]:
    value = os.environ.get(value_env)
    if value and value.strip():
        return value.strip(), value_env

    filename = os.environ.get(file_env)
    if not filename:
        raise ValueError(f"Set {value_env} or {file_env}.")

    path = Path(filename).expanduser()
    if not path.is_file():
        raise ValueError(f"{file_env} does not exist: {path}")

    value = path.read_text(encoding="utf-8").strip()
    if not value:
        raise ValueError(f"{file_env} is empty: {path}")

    return value, f"file:{path}"


def _azure_base_url(endpoint: str) -> str:
    endpoint = endpoint.strip().rstrip("/")
    parsed = urlparse(endpoint)
    if parsed.scheme != "https" or not parsed.netloc:
        raise ValueError("AZURE_OPENAI_ENDPOINT must be an https URL")

    if endpoint.endswith("/openai/v1"):
        return endpoint + "/"

    if "/openai/" in parsed.path:
        raise ValueError(
            "AZURE_OPENAI_ENDPOINT should be the Azure resource endpoint "
            "(https://<resource>.openai.azure.com) or end exactly in /openai/v1"
        )

    return endpoint + "/openai/v1/"


def load_azure_config() -> dict:
    provider = os.environ.get("OPENAI_PROVIDER", "azure").strip().lower()
    if provider != "azure":
        raise ValueError(
            f"This evaluation package is Azure-only; OPENAI_PROVIDER must be 'azure', got {provider!r}."
        )

    endpoint, endpoint_source = _read_value(
        "AZURE_OPENAI_ENDPOINT", "AZURE_OPENAI_ENDPOINT_FILE"
    )
    api_key, key_source = _read_value(
        "AZURE_OPENAI_API_KEY", "AZURE_OPENAI_API_KEY_FILE"
    )
    deployment, deployment_source = _read_value(
        "AZURE_OPENAI_DEPLOYMENT", "AZURE_OPENAI_DEPLOYMENT_FILE"
    )

    return {
        "base_url": _azure_base_url(endpoint),
        "api_key": api_key,
        "deployment": deployment,
        "endpoint_source": endpoint_source,
        "key_source": key_source,
        "deployment_source": deployment_source,
    }


def make_responses_client(*, logical_model: str, timeout: float, max_retries: int):
    """Return (OpenAI client, Azure deployment name, safe metadata).

    `logical_model` is retained only as experiment metadata. Azure Responses API
    requests use the deployment name from AZURE_OPENAI_DEPLOYMENT(_FILE).
    """
    from openai import OpenAI

    cfg = load_azure_config()
    client = OpenAI(
        api_key=cfg["api_key"],
        base_url=cfg["base_url"],
        timeout=timeout,
        max_retries=max_retries,
    )
    meta = {
        "provider": "azure_openai_v1",
        "logical_model": logical_model,
        "base_url": cfg["base_url"],
        "endpoint_source": cfg["endpoint_source"],
        "deployment": cfg["deployment"],
        "deployment_source": cfg["deployment_source"],
        "key_source": cfg["key_source"],
    }
    return client, cfg["deployment"], meta


def precheck_responses_config(logical_model: str) -> dict:
    """Validate Azure endpoint/key/deployment without sending a network request."""
    client, request_model, meta = make_responses_client(
        logical_model=logical_model,
        timeout=1.0,
        max_retries=0,
    )
    del client
    return {**meta, "request_model": request_model}


def _json_safe(value: Any) -> Any:
    """Convert SDK/Pydantic values to JSON-safe builtins without leaking reprs."""
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    if isinstance(value, dict):
        return {str(k): _json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(v) for v in value]
    if hasattr(value, "model_dump"):
        try:
            return _json_safe(value.model_dump())
        except Exception:
            return None
    try:
        json.dumps(value)
        return value
    except Exception:
        return None


def _extract_filter_entries(value: Any) -> list[dict]:
    value = _json_safe(value)
    if isinstance(value, list):
        return [v for v in value if isinstance(v, dict)]
    if isinstance(value, dict):
        return [value]
    return []


def _blocked_categories(entries: list[dict]) -> list[dict]:
    found: list[dict] = []
    for entry in entries:
        source_type = entry.get("source_type")
        results = entry.get("content_filter_results")
        if not isinstance(results, dict):
            continue
        for category, info in results.items():
            if isinstance(info, dict) and info.get("filtered") is True:
                found.append({
                    "category": str(category),
                    "severity": info.get("severity"),
                    "source_type": source_type,
                })
    return found


def content_filter_error_details(exc: Exception) -> dict | None:
    """Return normalized details for an Azure blocked-input 400, else None.

    The OpenAI SDK exposes this as BadRequestError. SDK versions differ slightly
    in whether the payload is available as `body`, nested under `error`, or via
    the exception's `code`, so this parser intentionally accepts all of those.
    It never includes the prompt itself.
    """
    try:
        from openai import BadRequestError
    except Exception:
        return None
    if not isinstance(exc, BadRequestError):
        return None

    body = _json_safe(getattr(exc, "body", None))
    if not isinstance(body, dict):
        body = {}
    error = body.get("error") if isinstance(body.get("error"), dict) else body
    code = getattr(exc, "code", None) or error.get("code")
    inner = error.get("innererror") if isinstance(error.get("innererror"), dict) else {}
    inner_code = inner.get("code")
    if code != "content_filter" and inner_code not in {
        "ContentFiltered", "ResponsibleAIPolicyViolation", "ContentFilter"
    }:
        return None

    entries = _extract_filter_entries(error.get("content_filters"))
    if not entries:
        entries = _extract_filter_entries(body.get("content_filters"))
    # Older Azure error shapes may use a singular result under innererror.
    if not entries and isinstance(inner.get("content_filter_result"), dict):
        entries = [{
            "blocked": True,
            "source_type": error.get("param") or "prompt",
            "content_filter_results": inner.get("content_filter_result"),
        }]

    status_code = getattr(exc, "status_code", None)
    details = {
        "blocked": True,
        "http_status": status_code,
        "code": code or "content_filter",
        "inner_code": inner_code,
        "param": error.get("param"),
        "message": error.get("message") or str(exc),
        "content_filters": entries,
        "blocked_categories": _blocked_categories(entries),
    }
    return details


def response_content_filter_details(response: Any) -> dict | None:
    """Return Azure Responses top-level content-filter annotations if present.

    Microsoft exposes `content_filters` as an Azure extension. Depending on the
    OpenAI SDK version it can live in model_extra or in model_dump().
    """
    candidates: list[Any] = []
    extra = getattr(response, "model_extra", None)
    if isinstance(extra, dict):
        candidates.append(extra.get("content_filters"))
    if hasattr(response, "model_dump"):
        try:
            dump = response.model_dump()
            if isinstance(dump, dict):
                candidates.append(dump.get("content_filters"))
        except Exception:
            pass
    direct = getattr(response, "content_filters", None)
    if direct is not None:
        candidates.append(direct)

    entries: list[dict] = []
    for candidate in candidates:
        entries = _extract_filter_entries(candidate)
        if entries:
            break
    if not entries:
        return None
    return {
        "blocked": any(e.get("blocked") is True for e in entries),
        "content_filters": entries,
        "blocked_categories": _blocked_categories(entries),
    }
