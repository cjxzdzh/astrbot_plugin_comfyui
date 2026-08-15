from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from workflow_inspector import (  # noqa: E402
    NodeParser,
    WorkflowMappingStore,
    default_node_parser_registry,
    inspect_workflow,
    validate_mapping,
    workflow_fingerprint,
)


def _workflow():
    return {
        "1": {"class_type": "TextEncodeQwenImageEditPlus", "_meta": {"title": "Positive Prompt"}, "inputs": {"text": ""}},
        "2": {"class_type": "TextEncodeQwenImageEditPlus", "_meta": {"title": "Negative Prompt"}, "inputs": {"text": ""}},
        "3": {"class_type": "ETN_LoadImageBase64", "_meta": {"title": "Identity Reference"}, "inputs": {"image": ""}},
        "4": {"class_type": "IPAdapterAdvanced", "inputs": {"image": ["3", 0], "weight": 0.8}},
        "5": {"class_type": "ControlNetApplyAdvanced", "inputs": {"image": ["3", 0], "strength": 0.5}},
        "6": {"class_type": "LoraLoader", "inputs": {"strength_model": 1.0, "strength_clip": 1.0}},
        "7": {"class_type": "KSampler", "inputs": {"seed": 1, "steps": 20, "cfg": 5, "sampler_name": "euler", "scheduler": "normal"}},
        "8": {"class_type": "SaveImage", "inputs": {"images": ["7", 0]}},
    }


class WorkflowInspectionTests(unittest.TestCase):
    def test_fingerprint_is_content_stable(self):
        first = _workflow()
        second = dict(reversed(list(first.items())))
        self.assertEqual(workflow_fingerprint(first), workflow_fingerprint(second))

    def test_anima_and_advanced_nodes_are_recognized(self):
        result = inspect_workflow(_workflow())
        names = {slot.name for slot in result.slots}
        self.assertTrue(result.compatible)
        self.assertIn("positive_prompt", names)
        self.assertIn("negative_prompt", names)
        self.assertIn("identity_image", names)
        self.assertIn("ipadapter_weight", names)
        self.assertIn("control_strength", names)
        self.assertIn("lora_strength", names)
        self.assertIn("sampler", names)
        self.assertIn("image_output", names)
        self.assertGreater(result.edge_count, 0)
        self.assertGreater(result.stage_count, 1)
        self.assertEqual(1, result.output_count)

    def test_reference_mask_video_identity_and_multi_output_families(self):
        workflow = {
            "1": {"class_type": "CLIPTextEncode", "_meta": {"title": "Positive Prompt"}, "inputs": {"text": ""}},
            "2": {"class_type": "LoadImage", "_meta": {"title": "Outfit Reference"}, "inputs": {"image": "outfit.png"}},
            "3": {"class_type": "LoadImage", "_meta": {"title": "Background Reference"}, "inputs": {"image": "room.png"}},
            "4": {"class_type": "LoadImage", "_meta": {"title": "Style Reference"}, "inputs": {"image": "style.png"}},
            "5": {"class_type": "LoadImageMask", "inputs": {"image": "mask.png", "mask": "alpha"}},
            "6": {"class_type": "VHS_LoadVideo", "inputs": {"video": "clip.mp4"}},
            "7": {"class_type": "InstantIDAdvanced", "inputs": {"image": ["2", 0], "weight": 0.75}},
            "8": {"class_type": "KSampler", "inputs": {"positive": ["1", 0], "seed": 9, "steps": 25}},
            "9": {"class_type": "SaveImage", "inputs": {"images": ["8", 0]}},
            "10": {"class_type": "PreviewImage", "inputs": {"images": ["8", 0]}},
            "11": {"class_type": "VHS_VideoCombine", "inputs": {"images": ["8", 0]}},
            "12": {"class_type": "ShowText", "inputs": {"text": "done"}},
        }
        result = inspect_workflow(workflow)
        names = {slot.name for slot in result.slots}
        self.assertTrue(result.compatible)
        self.assertTrue({"outfit_image", "background_image", "style_image"}.issubset(names))
        self.assertTrue({"mask", "video", "identity_image", "face_strength"}.issubset(names))
        self.assertTrue({"image_output", "video_output", "text_output"}.issubset(names))
        self.assertEqual(4, result.output_count)
        self.assertTrue({"mask_inpaint", "video_input", "face_identity"}.issubset(result.features))

    def test_manual_mapping_and_fingerprint_invalidation(self):
        workflow = _workflow()
        result = validate_mapping(
            workflow,
            {"positive_prompt": {"node_id": "1", "input_name": "text"}},
            expected_fingerprint=workflow_fingerprint(workflow),
        )
        self.assertTrue(result["ok"])
        changed = {**workflow, "9": {"class_type": "PreviewImage", "inputs": {"images": ["7", 0]}}}
        invalid = validate_mapping(changed, result["mapping"], expected_fingerprint=result["fingerprint"])
        self.assertFalse(invalid["ok"])
        self.assertIn("fingerprint changed", invalid["errors"][0])

    def test_mapping_store_is_bound_to_fingerprint(self):
        validation = validate_mapping(
            _workflow(),
            {"positive_prompt": {"node_id": "1", "input_name": "text"}},
        )
        with tempfile.TemporaryDirectory() as directory:
            store = WorkflowMappingStore(Path(directory) / "mappings.json")
            store.save("anima.json", validation)
            self.assertIsNotNone(store.load("anima.json", validation["fingerprint"]))
            self.assertIsNone(store.load("anima.json", "different"))

    def test_custom_node_adapter_pack_can_be_registered(self):
        registry = default_node_parser_registry()
        registry.register(NodeParser("custom", ("mycustomprompt",), (("prompt", "value", "prompt"),), "custom_pack"))
        result = inspect_workflow(
            {
                "1": {"class_type": "MyCustomPrompt", "_meta": {"title": "Positive"}, "inputs": {"value": ""}},
                "2": {"class_type": "SaveImage", "inputs": {"images": ["1", 0]}},
            },
            registry=registry,
        )
        self.assertTrue(result.compatible)
        self.assertIn("custom_pack", result.features)

    def test_broken_graph_link_fails_closed(self):
        result = inspect_workflow({
            "1": {"class_type": "Simple String", "_meta": {"title": "Positive"}, "inputs": {"text": ""}},
            "2": {"class_type": "SaveImage", "inputs": {"images": ["999", 0]}},
        })
        self.assertFalse(result.compatible)
        self.assertLessEqual(result.confidence, 0.4)
        self.assertTrue(any("broken graph links" in warning for warning in result.warnings))


if __name__ == "__main__":
    unittest.main()
