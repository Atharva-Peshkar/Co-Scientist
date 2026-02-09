from __future__ import annotations

import base64
import json
import logging
import time
from typing import Any, Dict, List, Optional

import requests

logger = logging.getLogger(__name__)
TRANSIENT_HTTP_CODES = {408, 425, 429, 500, 502, 503, 504}
TERMINATION_DISABLED_MESSAGE = (
    "Lambda instance termination is disabled unless explicitly enabled. "
    "Construct LambdaAPIClient(..., allow_termination=True) to allow termination."
)


class LambdaAPIError(RuntimeError):
    pass


class LambdaAPIClient:
    def __init__(
        self,
        api_key: str,
        base_url: str,
        request_timeout_sec: int = 30,
        max_retries: int = 4,
        retry_backoff_sec: float = 2.0,
        allow_termination: bool = False,
    ) -> None:
        self.api_key = api_key
        self.base_url = base_url.rstrip("/")
        self.request_timeout_sec = request_timeout_sec
        self.max_retries = max_retries
        self.retry_backoff_sec = retry_backoff_sec
        self.allow_termination = allow_termination

    @property
    def _headers(self) -> Dict[str, str]:
        token = base64.b64encode(f"{self.api_key}:".encode()).decode()
        return {
            "Authorization": f"Basic {token}",
            "Content-Type": "application/json",
        }

    def _request_json(self, method: str, path: str, payload: Optional[Dict[str, Any]], op_name: str) -> Dict[str, Any]:
        url = f"{self.base_url}{path}"
        body = json.dumps(payload) if payload is not None else None

        for attempt in range(1, self.max_retries + 1):
            try:
                response = requests.request(
                    method=method,
                    url=url,
                    headers=self._headers,
                    data=body,
                    timeout=self.request_timeout_sec,
                )
            except requests.RequestException as exc:
                if attempt >= self.max_retries:
                    raise LambdaAPIError(f"{op_name} failed after {attempt} attempts: network error: {exc}") from exc
                logger.warning(
                    "%s attempt %s/%s failed with network error: %s",
                    op_name,
                    attempt,
                    self.max_retries,
                    exc,
                )
                time.sleep(self.retry_backoff_sec * attempt)
                continue

            if response.status_code >= 400:
                text = response.text.strip()
                if response.status_code in TRANSIENT_HTTP_CODES and attempt < self.max_retries:
                    logger.warning(
                        "%s attempt %s/%s returned %s. Retrying.",
                        op_name,
                        attempt,
                        self.max_retries,
                        response.status_code,
                    )
                    time.sleep(self.retry_backoff_sec * attempt)
                    continue
                raise LambdaAPIError(
                    f"{op_name} failed with HTTP {response.status_code}: {text[:500] if text else '<empty>'}"
                )

            try:
                raw = response.json()
            except ValueError as exc:
                raise LambdaAPIError(f"{op_name} returned non-JSON response: {response.text[:500]}") from exc

            if not isinstance(raw, dict):
                raise LambdaAPIError(f"{op_name} returned unexpected payload type: {type(raw).__name__}")
            data = raw.get("data", {})
            if op_name == "list_instances" and isinstance(data, list):
                return {"instances": data}
            if isinstance(data, dict):
                return data
            raise LambdaAPIError(f"{op_name} response missing object 'data' field")

        raise LambdaAPIError(f"{op_name} failed after exhausting retries")

    def get_available_instance_types(self) -> Dict[str, Any]:
        """Return available instance types with region availability."""
        return self._request_json(
            method="GET",
            path="/instance-types",
            payload=None,
            op_name="get_instance_types",
        )

    def check_gpu_availability(self, gpu_types: List[str]) -> Dict[str, bool]:
        """Check which of the given GPU types are currently available.

        Lambda API /instance-types returns:
        {
          "data": {
            "gpu_1x_h100_sxm5": {
              "instance_type": {...},
              "regions_with_capacity_available": [{"name": "us-east-1", ...}, ...]
            },
            ...
          }
        }

        A GPU is available if regions_with_capacity_available is non-empty.
        """
        try:
            data = self.get_available_instance_types()
            available = {}
            for gpu in gpu_types:
                gpu_data = data.get(gpu, {})
                if isinstance(gpu_data, dict):
                    regions = gpu_data.get("regions_with_capacity_available", [])
                    available[gpu] = isinstance(regions, list) and len(regions) > 0
                else:
                    available[gpu] = bool(gpu_data)
            return available
        except Exception as exc:
            logger.warning("Failed to check GPU availability: %s", exc)
            return {gpu: False for gpu in gpu_types}

    def launch_instance(self, instance_type: str, region: Optional[str], ssh_key_names: list[str]) -> Dict[str, Any]:
        payload: Dict[str, Any] = {
            "instance_type_name": instance_type,
            "ssh_key_names": ssh_key_names,
        }
        if region:
            payload["region_name"] = region
        data = self._request_json(
            method="POST",
            path="/instance-operations/launch",
            payload=payload,
            op_name="launch_instance",
        )
        instance_ids = data.get("instance_ids") or []
        if not instance_ids:
            raise LambdaAPIError(f"launch_instance returned no instance_ids: {data}")
        return {"instance_id": instance_ids[0], "raw": data}

    def list_instances(self) -> Dict[str, Any]:
        return self._request_json(method="GET", path="/instances", payload=None, op_name="list_instances")

    def get_instance(self, instance_id: str) -> Dict[str, Any]:
        data = self._request_json(
            method="GET",
            path=f"/instances/{instance_id}",
            payload=None,
            op_name=f"get_instance({instance_id})",
        )
        if not isinstance(data, dict):
            raise LambdaAPIError(f"get_instance returned unexpected payload: {type(data).__name__}")
        return data

    def wait_for_ip(self, instance_id: str, timeout_sec: int = 600, poll_sec: int = 10) -> str:
        start = time.time()
        last_error: Optional[str] = None
        while time.time() - start < timeout_sec:
            try:
                data = self.list_instances()
                items = data.get("instances", [])
                for item in items:
                    if item.get("id") == instance_id and item.get("ip"):
                        return str(item["ip"])
            except Exception as exc:
                last_error = str(exc)
                logger.warning("wait_for_ip poll failed for %s: %s", instance_id, exc)
            time.sleep(poll_sec)
        if last_error:
            raise TimeoutError(f"Timed out waiting for IP for instance {instance_id}. Last poll error: {last_error}")
        raise TimeoutError(f"Timed out waiting for IP for instance {instance_id}")

    def terminate_instances(self, instance_ids: List[str]) -> Dict[str, Any]:
        if not self.allow_termination:
            raise LambdaAPIError(TERMINATION_DISABLED_MESSAGE)
        ids = [str(x) for x in (instance_ids or []) if str(x).strip()]
        if not ids:
            raise LambdaAPIError("terminate_instances called with empty instance_ids")
        payload: Dict[str, Any] = {"instance_ids": ids}
        return self._request_json(
            method="POST",
            path="/instance-operations/terminate",
            payload=payload,
            op_name=f"terminate_instances({len(ids)})",
        )

    def terminate_instance(self, instance_id: str) -> Dict[str, Any]:
        return self.terminate_instances([instance_id])

    def terminate_all_instances(self) -> Dict[str, Any]:
        if not self.allow_termination:
            raise LambdaAPIError(TERMINATION_DISABLED_MESSAGE)
        data = self.list_instances()
        items = data.get("instances", []) if isinstance(data, dict) else []
        ids = [ins.get("id") for ins in items if isinstance(ins, dict) and ins.get("id")]
        return self.terminate_instances([str(x) for x in ids if x])

    def safe_terminate_instance(self, instance_id: str) -> bool:
        if not self.allow_termination:
            logger.warning("Termination disabled: skipping terminate_instance(%s)", instance_id)
            return False
        try:
            self.terminate_instance(instance_id)
        except Exception as exc:
            logger.warning("terminate_instance(%s) failed: %s", instance_id, exc)
            return False
        return True
