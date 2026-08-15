from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from public_service import ComfyUIPublicService, PublicServiceError  # noqa: E402


WORKFLOW_NAME = "Anima+文本2+图片1.json"


def _workflow():
    return {
        "1": {"class_type": "Simple String", "_meta": {"title": "Positive Prompt"}, "inputs": {"text": ""}},
        "2": {"class_type": "Simple String", "_meta": {"title": "Negative Prompt"}, "inputs": {"text": ""}},
        "3": {"class_type": "ETN_LoadImageBase64", "_meta": {"title": "Identity Reference"}, "inputs": {"image": ""}},
        "4": {"class_type": "KSampler", "inputs": {"seed": 1, "steps": 20, "cfg": 5}},
        "5": {"class_type": "SaveImage", "inputs": {"images": ["4", 0]}},
    }


class PublicServiceTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        (self.root / WORKFLOW_NAME).write_text(json.dumps(_workflow()), encoding="utf-8")

        owner = self

        class FakeTransport:
            async def request(self, method, path, body):
                if path == "/prompt":
                    owner.submitted = body["prompt"]
                    return {"prompt_id": "task-1"}
                if path == "/queue" and method == "GET":
                    return {"queue_running": [], "queue_pending": []}
                if path == "/queue" and method == "POST":
                    return {}
                if path == "/interrupt":
                    return {}
                if path == "/history/task-1":
                    return {"task-1": {"outputs": {"5": {"images": [{"filename": "out.png", "type": "output"}]}}}}
                return {}

        self.submitted = None
        self.service = ComfyUIPublicService(
            workflows_dir=self.root,
            server_ip="127.0.0.1:8188",
            client_id="test-client",
            transport=FakeTransport(),
        )

    async def asyncTearDown(self):
        self.temp.cleanup()

    async def test_versions_list_and_inspection_are_structured(self):
        self.assertEqual("1.0", self.service.versions()["api_version"])
        listed = self.service.list_workflows()
        self.assertEqual(1, len(listed))
        self.assertTrue(listed[0]["inspection"]["compatible"])

    async def test_named_slots_submit_status_result_and_cancel(self):
        result = await self.service.submit_generation(
            WORKFLOW_NAME,
            {
                "positive_prompt": "summer pajamas",
                "negative_prompt": "sweater",
                "identity_image": "base64-value",
                "steps": 28,
            },
        )
        self.assertEqual("task-1", result["task_id"])
        self.assertEqual("summer pajamas", self.submitted["1"]["inputs"]["text"])
        self.assertEqual("sweater", self.submitted["2"]["inputs"]["text"])
        self.assertEqual("base64-value", self.submitted["3"]["inputs"]["image"])
        self.assertEqual(28, self.submitted["4"]["inputs"]["steps"])
        self.assertEqual("finished_or_unknown", (await self.service.get_status("task-1"))["status"])
        self.assertEqual("completed", (await self.service.get_result("task-1"))["status"])
        self.assertEqual("cancel_requested", (await self.service.cancel("task-1"))["status"])

    async def test_unknown_slot_and_path_escape_fail_closed(self):
        with self.assertRaises(PublicServiceError):
            self.service.prepare_generation(WORKFLOW_NAME, {"arbitrary_node_input": "bad"})
        with self.assertRaises(PublicServiceError):
            self.service.inspect_workflow("../outside.json")


if __name__ == "__main__":
    unittest.main()
