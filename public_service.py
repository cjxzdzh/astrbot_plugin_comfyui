# -*- coding: utf-8 -*-
"""Stable public service for image-engine integrations.

This API is intentionally independent from the LLM tool classes in main.py.
"""
from __future__ import annotations

import copy
import json
from pathlib import Path
from typing import Any, Mapping

try:
    from .workflow_inspector import (
        MANIFEST_VERSION,
        WorkflowMappingError,
        WorkflowMappingStore,
        inspect_workflow,
        validate_mapping,
    )
except ImportError:  # Standalone contract tests and migration tooling.
    from workflow_inspector import (
        MANIFEST_VERSION,
        WorkflowMappingError,
        WorkflowMappingStore,
        inspect_workflow,
        validate_mapping,
    )


PUBLIC_API_VERSION = "1.0"
PLUGIN_COMPATIBILITY = ("1.0.1", "1.0.2", "1.1.0")
_ALLOWED_SLOT_NAMES = {
    "positive_prompt", "negative_prompt", "text", "seed", "steps", "cfg", "sampler", "scheduler",
    "lora_strength", "lora_clip_strength", "ipadapter_weight", "face_strength", "control_strength",
    "identity_image", "outfit_image", "background_image", "style_image", "control_image", "mask", "video",
}


class PublicServiceError(RuntimeError):
    pass


class ComfyUIPublicService:
    def __init__(
        self,
        *,
        workflows_dir: Path,
        server_ip: str,
        client_id: str,
        mapping_path: Path | None = None,
        transport: Any = None,
    ) -> None:
        self.workflows_dir = Path(workflows_dir)
        self.server_ip = server_ip.rstrip("/")
        if not self.server_ip.startswith(("http://", "https://")):
            self.server_ip = f"http://{self.server_ip}"
        self.client_id = client_id
        self.mapping_store = WorkflowMappingStore(mapping_path or self.workflows_dir.parent / "workflow_mappings_v1.json")
        self.transport = transport

    def versions(self) -> dict[str, Any]:
        return {
            "api_version": PUBLIC_API_VERSION,
            "manifest_version": MANIFEST_VERSION,
            "compatible_plugin_versions": list(PLUGIN_COMPATIBILITY),
        }

    def _path(self, workflow_id: str) -> Path:
        filename = Path(str(workflow_id)).name
        if filename != str(workflow_id) or not filename.endswith(".json"):
            raise PublicServiceError("invalid workflow id")
        path = (self.workflows_dir / filename).resolve()
        root = self.workflows_dir.resolve()
        if root not in path.parents or not path.is_file():
            raise PublicServiceError("workflow not found")
        return path

    def _load(self, workflow_id: str) -> dict[str, Any]:
        value = json.loads(self._path(workflow_id).read_text(encoding="utf-8"))
        if not isinstance(value, dict):
            raise PublicServiceError("workflow root must be an object")
        return value

    def list_workflows(self) -> list[dict[str, Any]]:
        result = []
        if not self.workflows_dir.is_dir():
            return result
        for path in sorted(self.workflows_dir.glob("*.json")):
            inspection = inspect_workflow(self._load(path.name))
            result.append({
                "id": path.name,
                "filename": path.name,
                "name": path.stem.split("+")[0],
                "inspection": inspection.as_dict(),
            })
        return result

    def inspect_workflow(self, workflow_id: str) -> dict[str, Any]:
        return inspect_workflow(self._load(workflow_id)).as_dict()

    def validate_mapping(self, workflow_id: str, mapping: Mapping[str, Any], *, save: bool = False) -> dict[str, Any]:
        workflow = self._load(workflow_id)
        inspection = inspect_workflow(workflow)
        result = validate_mapping(workflow, mapping, expected_fingerprint=inspection.fingerprint)
        if save and result["ok"]:
            self.mapping_store.save(workflow_id, result)
        return result

    def _resolve_mapping(self, workflow_id: str, workflow: Mapping[str, Any], supplied: Mapping[str, Any] | None) -> dict[str, Any]:
        inspection = inspect_workflow(workflow)
        if supplied is not None:
            result = validate_mapping(workflow, supplied, expected_fingerprint=inspection.fingerprint)
            if not result["ok"]:
                raise WorkflowMappingError("; ".join(result["errors"]))
            return result["mapping"]
        stored = self.mapping_store.load(workflow_id, inspection.fingerprint)
        if stored is not None:
            return stored
        inferred: dict[str, Any] = {}
        for slot in inspection.slots:
            if slot.name in inferred:
                continue
            inferred[slot.name] = {
                "node_id": slot.node_id,
                "input_name": slot.input_name,
                "output_index": slot.output_index,
                "role": slot.role,
            }
        return inferred

    def prepare_generation(
        self,
        workflow_id: str,
        slots: Mapping[str, Any],
        *,
        mapping: Mapping[str, Any] | None = None,
    ) -> tuple[dict[str, Any], dict[str, Any]]:
        workflow = self._load(workflow_id)
        resolved = self._resolve_mapping(workflow_id, workflow, mapping)
        modified = copy.deepcopy(workflow)
        applied: list[str] = []
        for slot_name, value in slots.items():
            if slot_name not in _ALLOWED_SLOT_NAMES and not slot_name.startswith("reference_image_"):
                raise PublicServiceError(f"slot is not allow-listed: {slot_name}")
            target = resolved.get(slot_name)
            if not isinstance(target, Mapping):
                raise PublicServiceError(f"workflow has no mapping for slot: {slot_name}")
            node_id = str(target.get("node_id") or "")
            input_name = str(target.get("input_name") or "")
            node = modified.get(node_id)
            if not isinstance(node, dict) or not input_name:
                raise PublicServiceError(f"slot {slot_name} is not an input slot")
            inputs = node.get("inputs")
            if not isinstance(inputs, dict) or input_name not in inputs:
                raise PublicServiceError(f"mapped input disappeared for slot: {slot_name}")
            inputs[input_name] = value
            applied.append(slot_name)
        return modified, {
            "workflow_id": workflow_id,
            "fingerprint": inspect_workflow(workflow).fingerprint,
            "applied_slots": applied,
            "mapping_version": MANIFEST_VERSION,
        }

    async def submit_generation(self, workflow_id: str, slots: Mapping[str, Any], *, mapping: Mapping[str, Any] | None = None) -> dict[str, Any]:
        workflow, report = self.prepare_generation(workflow_id, slots, mapping=mapping)
        response = await self._request(
            "POST",
            "/prompt",
            json_body={"client_id": self.client_id, "prompt": workflow},
            timeout=20.0,
        )
        prompt_id = str(response.get("prompt_id") or "")
        if not prompt_id:
            raise PublicServiceError("ComfyUI did not return prompt_id")
        return {"task_id": prompt_id, "status": "submitted", **report}

    async def get_status(self, task_id: str) -> dict[str, Any]:
        queue = await self._request("GET", "/queue")
        for status, key in (("running", "queue_running"), ("pending", "queue_pending")):
            if any(len(item) > 1 and str(item[1]) == task_id for item in queue.get(key, [])):
                return {"task_id": task_id, "status": status}
        return {"task_id": task_id, "status": "finished_or_unknown"}

    async def get_result(self, task_id: str) -> dict[str, Any]:
        history = await self._request("GET", f"/history/{task_id}")
        item = history.get(task_id) if isinstance(history, dict) else None
        outputs = item.get("outputs") if isinstance(item, dict) and isinstance(item.get("outputs"), dict) else {}
        media = []
        for node_id, output in outputs.items():
            if not isinstance(output, dict):
                continue
            for kind in ("images", "gifs", "audio", "text"):
                values = output.get(kind)
                if isinstance(values, list):
                    for value in values:
                        entry = {"node_id": str(node_id), "kind": kind, "value": value}
                        if kind in {"images", "gifs", "audio"} and isinstance(value, Mapping):
                            filename = str(value.get("filename") or "")
                            if filename:
                                from urllib.parse import urlencode

                                query = urlencode({
                                    "filename": filename,
                                    "subfolder": str(value.get("subfolder") or ""),
                                    "type": str(value.get("type") or "output"),
                                })
                                entry["url"] = f"{self.server_ip}/view?{query}"
                        media.append(entry)
        return {"task_id": task_id, "status": "completed" if item else "not_found", "outputs": media}

    async def cancel(self, task_id: str) -> dict[str, Any]:
        status = await self.get_status(task_id)
        if status.get("status") == "running":
            await self._request("POST", "/interrupt", json_body={})
        await self._request("POST", "/queue", json_body={"delete": [task_id]})
        return {"task_id": task_id, "status": "cancel_requested", "previous_status": status.get("status")}

    async def _request(
        self,
        method: str,
        path: str,
        *,
        json_body: Mapping[str, Any] | None = None,
        timeout: float = 10.0,
    ) -> dict[str, Any]:
        if self.transport is not None and hasattr(self.transport, "request"):
            value = await self.transport.request(method, path, json_body)
            if not isinstance(value, dict):
                raise PublicServiceError("transport returned a non-object response")
            return value
        try:
            import httpx
        except ImportError as exc:
            raise PublicServiceError("httpx is required for ComfyUI network calls") from exc
        async with httpx.AsyncClient(timeout=timeout) as client:
            response = await client.request(
                method,
                f"{self.server_ip}{path}",
                json=dict(json_body) if json_body is not None else None,
            )
            response.raise_for_status()
            value = response.json()
        if not isinstance(value, dict):
            raise PublicServiceError("ComfyUI returned a non-object response")
        return value
