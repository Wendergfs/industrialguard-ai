"""Smoke-test the Compose deployment through its public Nginx origin.

Uses one in-memory synthetic PNG and the development mock provider only.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import time
import uuid
from io import BytesIO
from urllib.error import HTTPError, URLError
from urllib.parse import urlencode
from urllib.request import Request, urlopen

from PIL import Image


def get_json(base_url: str, path: str) -> dict:
    with urlopen(base_url.rstrip("/") + path, timeout=10) as response:
        return json.loads(response.read())


def post_synthetic_image(base_url: str) -> dict:
    image_buffer = BytesIO()
    Image.new("RGB", (48, 32), color=(170, 90, 45)).save(image_buffer, format="PNG")
    boundary = "industrialguard-" + uuid.uuid4().hex
    image_bytes = image_buffer.getvalue()
    body = (
        ("--" + boundary + "\r\n").encode()
        + b'Content-Disposition: form-data; name="file"; filename="synthetic-smoke.png"\r\n'
        + b"Content-Type: image/png\r\n\r\n"
        + image_bytes
        + ("\r\n--" + boundary + "--\r\n").encode()
    )
    request = Request(
        base_url.rstrip("/") + "/api/v1/predict",
        data=body,
        headers={"Content-Type": "multipart/form-data; boundary=" + boundary},
        method="POST",
    )
    with urlopen(request, timeout=30) as response:
        return json.loads(response.read())


def check_frontend(base_url: str) -> None:
    with urlopen(base_url.rstrip("/") + "/", timeout=10) as response:
        html = response.read().decode("utf-8")
    if "IndustrialGuard AI" not in html:
        raise RuntimeError("Nginx did not serve the IndustrialGuard frontend shell")
    bundle = re.search(r'src="(/assets/[^\"]+\.js)"', html)
    if bundle is None:
        raise RuntimeError(
            "Frontend entry bundle was not referenced by the served page"
        )
    with urlopen(base_url.rstrip("/") + bundle.group(1), timeout=10) as response:
        javascript = response.read().decode("utf-8")
    if "SYNTHETIC" not in javascript:
        raise RuntimeError(
            "The built frontend does not contain the synthetic result label"
        )


def wait_until_ready(base_url: str, timeout_seconds: int = 90) -> None:
    deadline = time.monotonic() + timeout_seconds
    last_error: Exception | None = None
    while time.monotonic() < deadline:
        try:
            health = get_json(base_url, "/api/v1/health")
            readiness = get_json(base_url, "/api/v1/ready")
            if health.get("status") == "ok" and readiness.get("status") == "ready":
                return
            last_error = RuntimeError("API health or readiness has not passed yet")
        except (HTTPError, URLError, TimeoutError, json.JSONDecodeError) as exc:
            last_error = exc
        time.sleep(2)
    raise RuntimeError("Deployment did not become ready: " + str(last_error))


def run(base_url: str) -> None:
    wait_until_ready(base_url)
    check_frontend(base_url)
    health = get_json(base_url, "/api/v1/health")
    if health.get("status") != "ok":
        raise RuntimeError("Health endpoint did not report ok")
    readiness = get_json(base_url, "/api/v1/ready")
    if readiness.get("status") != "ready":
        raise RuntimeError("Readiness endpoint did not report ready")

    prediction = post_synthetic_image(base_url)
    if prediction.get("status") != "success" or prediction.get("synthetic") is not True:
        raise RuntimeError("Synthetic mock prediction did not return a marked success")
    prediction_id = prediction.get("prediction_id")
    if not isinstance(prediction_id, str) or not prediction_id:
        raise RuntimeError("Prediction response did not include an ID")

    detail = get_json(base_url, "/api/v1/results/" + prediction_id)
    if (
        detail.get("prediction_id") != prediction_id
        or detail.get("synthetic") is not True
    ):
        raise RuntimeError(
            "Persisted prediction detail did not match the synthetic response"
        )
    params = urlencode({"limit": 20, "sort_by": "created_at", "sort_order": "desc"})
    history = get_json(base_url, "/api/v1/results?" + params)
    if not any(
        item.get("prediction_id") == prediction_id for item in history.get("items", [])
    ):
        raise RuntimeError(
            "Prediction was not returned through the Nginx-proxied history endpoint"
        )
    print(
        "PASS: Nginx frontend, health, readiness, synthetic prediction, detail, and history."
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-url", default="http://127.0.0.1:8080")
    arguments = parser.parse_args()
    try:
        run(arguments.base_url)
    except (
        HTTPError,
        URLError,
        RuntimeError,
        TimeoutError,
        json.JSONDecodeError,
    ) as exc:
        print("Deployment smoke test failed: " + str(exc), file=sys.stderr)
        raise SystemExit(1) from exc
