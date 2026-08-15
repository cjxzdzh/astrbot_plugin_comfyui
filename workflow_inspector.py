# -*- coding: utf-8 -*-
"""Versioned ComfyUI workflow inspection and named-slot mapping."""
from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Iterable, Mapping


MANIFEST_VERSION = 1


class WorkflowMappingError(ValueError):
    pass


def workflow_fingerprint(workflow: Mapping[str, Any]) -> str:
    payload = json.dumps(workflow, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


@dataclass(frozen=True, slots=True)
class SlotCandidate:
    name: str
    node_id: str
    input_name: str = ""
    output_index: int | None = None
    role: str = ""
    parser: str = "generic"
    confidence: float = 0.5
    required: bool = False


@dataclass(frozen=True, slots=True)
class WorkflowInspection:
    manifest_version: int
    fingerprint: str
    node_count: int
    edge_count: int = 0
    stage_count: int = 0
    output_count: int = 0
    slots: tuple[SlotCandidate, ...] = ()
    features: tuple[str, ...] = ()
    unknown_node_types: tuple[str, ...] = ()
    confidence: float = 0.0
    compatible: bool = False
    warnings: tuple[str, ...] = ()

    def as_dict(self) -> dict[str, Any]:
        value = asdict(self)
        value["slots"] = [asdict(item) for item in self.slots]
        return value


@dataclass(frozen=True, slots=True)
class NodeParser:
    name: str
    class_types: tuple[str, ...]
    slots: tuple[tuple[str, str, str], ...] = ()
    feature: str = ""

    def matches(self, class_type: str) -> bool:
        lowered = class_type.lower()
        return any(token.lower() in lowered for token in self.class_types)


class NodeParserRegistry:
    def __init__(self, parsers: Iterable[NodeParser] = ()) -> None:
        self._parsers = list(parsers)

    def register(self, parser: NodeParser) -> None:
        self._parsers.append(parser)

    def match(self, class_type: str) -> list[NodeParser]:
        return [parser for parser in self._parsers if parser.matches(class_type)]


def default_node_parser_registry() -> NodeParserRegistry:
    return NodeParserRegistry(
        (
            NodeParser("simple_string", ("simple string",), (("prompt", "text", "prompt"), ("prompt", "string", "prompt")), "text"),
            NodeParser("clip_text", ("cliptextencode", "text encode", "textencodeqwen", "qwen", "anima"), (("prompt", "text", "prompt"),), "model_text_encoder"),
            NodeParser("base64_image", ("etn_loadimagebase64",), (("reference_image", "image", "image"),), "image_input"),
            NodeParser("load_image", ("loadimage",), (("reference_image", "image", "image"),), "image_input"),
            NodeParser("mask", ("mask", "inpaint"), (("mask", "mask", "mask"), ("mask", "image", "mask")), "mask_inpaint"),
            NodeParser("video", ("vhs_loadvideo", "loadvideo"), (("video", "video", "video"),), "video_input"),
            NodeParser("ipadapter", ("ipadapter",), (("reference_image", "image", "identity"), ("ipadapter_weight", "weight", "parameter")), "ipadapter"),
            NodeParser("faceid", ("faceid", "instantid", "pulid"), (("identity_image", "image", "identity"), ("face_strength", "weight", "parameter")), "face_identity"),
            NodeParser("controlnet", ("controlnet",), (("control_image", "image", "control"), ("control_strength", "strength", "parameter")), "controlnet"),
            NodeParser("lora", ("lora",), (("lora_strength", "strength_model", "parameter"), ("lora_clip_strength", "strength_clip", "parameter")), "lora"),
            NodeParser("sampler", ("ksampler", "samplercustom", "sampler"), (("seed", "seed", "parameter"), ("seed", "noise_seed", "parameter"), ("steps", "steps", "parameter"), ("cfg", "cfg", "parameter"), ("sampler", "sampler_name", "parameter"), ("scheduler", "scheduler", "parameter")), "sampler_scheduler"),
            NodeParser("image_output", ("saveimage", "previewimage"), (("image_output", "", "output"),), "image_output"),
            NodeParser("video_output", ("vhs_videocombine", "savevideo", "animatediff"), (("video_output", "", "output"),), "video_output"),
            NodeParser("text_output", ("showtext|pysssss", "showtext"), (("text_output", "", "output"),), "text_output"),
        )
    )


def _node_title(node: Mapping[str, Any]) -> str:
    meta = node.get("_meta") if isinstance(node.get("_meta"), Mapping) else {}
    return str(meta.get("title") or node.get("title") or "").strip().lower()


def _specialize_prompt_slot(candidate: SlotCandidate, title: str) -> SlotCandidate:
    if candidate.role != "prompt":
        return candidate
    if any(token in title for token in ("negative", "负面", "负向", "反向")):
        return SlotCandidate(**{**asdict(candidate), "name": "negative_prompt", "confidence": 0.98})
    if any(token in title for token in ("positive", "正面", "正向", "提示词")):
        return SlotCandidate(**{**asdict(candidate), "name": "positive_prompt", "confidence": 0.95})
    return SlotCandidate(**{**asdict(candidate), "name": "positive_prompt", "confidence": 0.72})


def _specialize_image_slot(candidate: SlotCandidate, title: str) -> SlotCandidate:
    if candidate.name != "reference_image":
        return candidate
    variants = (
        ("identity_image", ("identity", "face", "角色", "身份", "脸"), "identity"),
        ("outfit_image", ("outfit", "clothes", "服装", "穿搭"), "outfit"),
        ("background_image", ("background", "scene", "背景", "场景"), "background"),
        ("style_image", ("style", "风格"), "style"),
        ("control_image", ("control", "pose", "depth", "canny", "控制", "姿势", "深度"), "control"),
    )
    for name, markers, role in variants:
        if any(marker in title for marker in markers):
            return SlotCandidate(**{**asdict(candidate), "name": name, "role": role, "confidence": 0.96})
    return candidate


def inspect_workflow(
    workflow: Mapping[str, Any],
    *,
    registry: NodeParserRegistry | None = None,
) -> WorkflowInspection:
    registry = registry or default_node_parser_registry()
    slots: list[SlotCandidate] = []
    features: set[str] = set()
    unknown: set[str] = set()
    nodes = {str(key): value for key, value in workflow.items() if isinstance(value, Mapping)}
    edges: set[tuple[str, str]] = set()
    broken_links: list[str] = []
    for target_id, node in nodes.items():
        inputs = node.get("inputs") if isinstance(node.get("inputs"), Mapping) else {}
        for input_name, value in inputs.items():
            if isinstance(value, (list, tuple)) and len(value) == 2 and isinstance(value[0], str):
                source_id = str(value[0])
                if source_id in nodes:
                    edges.add((source_id, target_id))
                else:
                    broken_links.append(f"{target_id}.{input_name}->{source_id}")
    for node_id, node in nodes.items():
        class_type = str(node.get("class_type") or node.get("type") or "").strip()
        parsers = registry.match(class_type)
        if not parsers:
            if class_type:
                unknown.add(class_type)
            continue
        inputs = node.get("inputs") if isinstance(node.get("inputs"), Mapping) else {}
        title = _node_title(node)
        for parser in parsers:
            if parser.feature:
                features.add(parser.feature)
            for name, input_name, role in parser.slots:
                if input_name and input_name not in inputs:
                    continue
                candidate = SlotCandidate(
                    name=name,
                    node_id=node_id,
                    input_name=input_name,
                    output_index=0 if role == "output" else None,
                    role=role,
                    parser=parser.name,
                    confidence=0.88 if input_name else 0.82,
                )
                candidate = _specialize_prompt_slot(candidate, title)
                slots.append(_specialize_image_slot(candidate, title))

    # Multiple image slots are made addressable while retaining semantic roles.
    image_index = 0
    normalized: list[SlotCandidate] = []
    for slot in slots:
        if slot.name == "reference_image":
            image_index += 1
            normalized.append(SlotCandidate(**{**asdict(slot), "name": f"reference_image_{image_index}"}))
        else:
            normalized.append(slot)
    names = {slot.name for slot in normalized}
    has_prompt = bool(names & {"positive_prompt", "text"})
    has_output = bool(names & {"image_output", "video_output", "text_output"})
    confidence = min(1.0, (0.45 if has_prompt else 0.0) + (0.45 if has_output else 0.0) + (0.1 if normalized else 0.0))
    indegree = {node_id: 0 for node_id in nodes}
    adjacency = {node_id: [] for node_id in nodes}
    for source, target in edges:
        adjacency[source].append(target)
        indegree[target] += 1
    frontier = [node_id for node_id, degree in indegree.items() if degree == 0]
    visited = 0
    stages = 0
    while frontier:
        stages += 1
        next_frontier: list[str] = []
        for source in frontier:
            visited += 1
            for target in adjacency[source]:
                indegree[target] -= 1
                if indegree[target] == 0:
                    next_frontier.append(target)
        frontier = next_frontier
    has_cycle = bool(nodes and visited != len(nodes))
    warnings = []
    if not has_prompt:
        warnings.append("no recognized prompt input")
    if not has_output:
        warnings.append("no recognized output node")
    if broken_links:
        warnings.append("broken graph links: " + ", ".join(broken_links[:5]))
    if has_cycle:
        warnings.append("workflow graph contains a cycle")
    graph_valid = not broken_links and not has_cycle
    return WorkflowInspection(
        manifest_version=MANIFEST_VERSION,
        fingerprint=workflow_fingerprint(workflow),
        node_count=len(nodes),
        edge_count=len(edges),
        stage_count=stages,
        output_count=sum(slot.role == "output" for slot in normalized),
        slots=tuple(normalized),
        features=tuple(sorted(features)),
        unknown_node_types=tuple(sorted(unknown)),
        confidence=confidence if graph_valid else min(confidence, 0.4),
        compatible=has_prompt and has_output and graph_valid,
        warnings=tuple(warnings),
    )


def validate_mapping(
    workflow: Mapping[str, Any],
    mapping: Mapping[str, Any],
    *,
    expected_fingerprint: str = "",
) -> dict[str, Any]:
    inspection = inspect_workflow(workflow)
    errors: list[str] = []
    warnings: list[str] = list(inspection.warnings)
    if expected_fingerprint and expected_fingerprint != inspection.fingerprint:
        errors.append("workflow fingerprint changed; mapping must be reviewed")
    nodes = {str(key): value for key, value in workflow.items() if isinstance(value, Mapping)}
    normalized: dict[str, dict[str, Any]] = {}
    for slot_name, raw in mapping.items():
        if not isinstance(raw, Mapping):
            errors.append(f"slot {slot_name!r} must be an object")
            continue
        node_id = str(raw.get("node_id") or "")
        input_name = str(raw.get("input_name") or "")
        output_index = raw.get("output_index")
        node = nodes.get(node_id)
        if node is None:
            errors.append(f"slot {slot_name!r} refers to missing node {node_id!r}")
            continue
        inputs = node.get("inputs") if isinstance(node.get("inputs"), Mapping) else {}
        if input_name and input_name not in inputs:
            errors.append(f"slot {slot_name!r} refers to missing input {input_name!r}")
            continue
        if not input_name and output_index is None:
            errors.append(f"slot {slot_name!r} needs input_name or output_index")
            continue
        normalized[str(slot_name)] = {
            "node_id": node_id,
            "input_name": input_name,
            "output_index": int(output_index) if output_index is not None else None,
            "role": str(raw.get("role") or ""),
        }
    return {
        "ok": not errors,
        "manifest_version": MANIFEST_VERSION,
        "fingerprint": inspection.fingerprint,
        "mapping": normalized,
        "errors": errors,
        "warnings": warnings,
        "inspection": inspection.as_dict(),
    }


class WorkflowMappingStore:
    """Fingerprint-bound mapping storage; a changed workflow fails closed."""

    def __init__(self, path: Path) -> None:
        self.path = path

    def _read(self) -> dict[str, Any]:
        if not self.path.is_file():
            return {"manifest_version": MANIFEST_VERSION, "workflows": {}}
        try:
            value = json.loads(self.path.read_text(encoding="utf-8"))
            return value if isinstance(value, dict) else {"manifest_version": MANIFEST_VERSION, "workflows": {}}
        except (OSError, ValueError):
            return {"manifest_version": MANIFEST_VERSION, "workflows": {}}

    def save(self, workflow_id: str, validation: Mapping[str, Any]) -> None:
        if not validation.get("ok"):
            raise WorkflowMappingError("cannot save an invalid mapping")
        value = self._read()
        workflows = value.setdefault("workflows", {})
        workflows[str(workflow_id)] = {
            "fingerprint": validation.get("fingerprint"),
            "mapping": validation.get("mapping"),
        }
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.path.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8")

    def load(self, workflow_id: str, fingerprint: str) -> dict[str, Any] | None:
        item = (self._read().get("workflows") or {}).get(str(workflow_id))
        if not isinstance(item, Mapping) or item.get("fingerprint") != fingerprint:
            return None
        mapping = item.get("mapping")
        return dict(mapping) if isinstance(mapping, Mapping) else None
