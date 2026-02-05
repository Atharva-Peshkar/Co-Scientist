from __future__ import annotations

import base64
import json
import logging
import time
from typing import Any, Dict, Optional

import requests

logger = logging.getLogger(__name__)


class LambdaAPIClient:
    def __init__(self, api_key: str, base_url: str) -> None:
        self.api_key = api_key
        self.base_url = base_url.rstrip("/")

    @property
    def _headers(self) -> Dict[str, str]:
        token = base64.b64encode(f"{self.api_key}:".encode()).decode()
        return {
            "Authorization": f"Basic {token}",
            "Content-Type": "application/json",
        }

    def launch_instance(self, instance_type: str, region: Optional[str], ssh_key_names: list[str]) -> Dict[str, Any]:
        payload: Dict[str, Any] = {
            "instance_type_name": instance_type,
            "ssh_key_names": ssh_key_names,
        }
        if region:
            payload["region_name"] = region
        r = requests.post(
            f"{self.base_url}/instance-operations/launch",
            headers=self._headers,
            data=json.dumps(payload),
            timeout=30,
        )
        r.raise_for_status()
        data = r.json().get("data", {})
        instance_ids = data.get("instance_ids") or []
        if not instance_ids:
            raise RuntimeError(f"Lambda launch failed: {r.text}")
        return {"instance_id": instance_ids[0], "raw": data}

    def list_instances(self) -> Dict[str, Any]:
        r = requests.get(f"{self.base_url}/instances", headers=self._headers, timeout=30)
        r.raise_for_status()
        return r.json().get("data", {})

    def wait_for_ip(self, instance_id: str, timeout_sec: int = 600, poll_sec: int = 10) -> str:
        start = time.time()
        while time.time() - start < timeout_sec:
            data = self.list_instances()
            items = data.get("instances", [])
            for item in items:
                if item.get("id") == instance_id and item.get("ip"):
                    return str(item["ip"])
            time.sleep(poll_sec)
        raise TimeoutError(f"Timed out waiting for IP for instance {instance_id}")

    def terminate_instance(self, instance_id: str) -> None:
        payload = {"instance_ids": [instance_id]}
        r = requests.post(
            f"{self.base_url}/instance-operations/terminate",
            headers=self._headers,
            data=json.dumps(payload),
            timeout=30,
        )
        if r.status_code >= 400:
            logger.error("Failed to terminate instance %s: %s", instance_id, r.text)
            r.raise_for_status()

    def terminate_all_instances(self) -> None:
        data = self.list_instances()
        ids = [ins.get("id") for ins in data.get("instances", []) if ins.get("id")]
        if not ids:
            return
        payload = {"instance_ids": ids}
        r = requests.post(
            f"{self.base_url}/instance-operations/terminate",
            headers=self._headers,
            data=json.dumps(payload),
            timeout=30,
        )
        r.raise_for_status()
