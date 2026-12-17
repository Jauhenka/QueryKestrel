import io
import json
import os
import tempfile
import threading
import unittest
from contextlib import redirect_stdout
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from unittest.mock import patch

from querykestrel import QueryKestrel
from querykestrel.__main__ import main
from querykestrel.agent import schemas
from querykestrel.config import configure
from querykestrel.resolver import Attachment


class StandaloneTests(unittest.TestCase):
    def setUp(self):
        env = {
            "LLM_API_KEY": "test-only",
            "LLM_BASE_URL": "https://model.invalid/v1",
            "LLM_MODEL": "local-test",
            "SECOND_PASS_ENABLED": "false",
        }
        self.enterContext(patch.dict(os.environ, env, clear=True))
        self.directory = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.enterContext(patch("querykestrel.config.Path.cwd", return_value=self.directory))
        self.file = self.directory / "colors.txt"
        self.file.write_text("The favorite color is green.", encoding="utf-8")

    def test_cli_uses_local_file_and_real_sdk_without_network(self):
        messages = [
            {"content": '{"path":"fast","complexity":"simple"}'},
            {
                "content": None,
                "tool_calls": [
                    {
                        "id": "call_1",
                        "type": "function",
                        "function": {"name": "read_question_attachment", "arguments": "{}"},
                    }
                ],
            },
            {"content": "green"},
            {
                "content": json.dumps(
                    {
                        "verdict": "SUPPORTED",
                        "complete": True,
                        "format_ok": True,
                        "support": ["E1"],
                        "contradictions": [],
                        "missing": [],
                        "repair": "",
                    }
                )
            },
        ]
        requests = []

        class Endpoint(BaseHTTPRequestHandler):
            def log_message(self, *args):
                pass

            def do_POST(self):
                if self.path != "/v1/chat/completions" or len(requests) >= len(messages):
                    self.send_error(400)
                    return
                payload = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                requests.append(payload)
                message = messages[len(requests) - 1]
                body = json.dumps(
                    {
                        "id": "test",
                        "object": "chat.completion",
                        "created": 1,
                        "model": payload["model"],
                        "choices": [
                            {
                                "index": 0,
                                "message": {"role": "assistant", **message},
                                "finish_reason": "tool_calls" if "tool_calls" in message else "stop",
                            }
                        ],
                        "usage": {"prompt_tokens": 20, "completion_tokens": 5, "total_tokens": 25},
                    }
                ).encode()
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

        server = self.enterContext(HTTPServer(("127.0.0.1", 0), Endpoint))
        threading.Thread(target=server.serve_forever, daemon=True).start()
        self.addCleanup(server.shutdown)
        os.environ["LLM_BASE_URL"] = f"http://127.0.0.1:{server.server_port}/v1"

        output = io.StringIO()
        args = [
            "querykestrel",
            "--question",
            "Which color is preferred in the file?",
            "--file",
            str(self.file),
            "--json",
        ]
        with patch("sys.argv", args), redirect_stdout(output):
            status = main()
        result = json.loads(output.getvalue())
        self.assertEqual(status, 0, result.get("step_errors"))
        self.assertEqual(result["final_answer"], "green")
        self.assertEqual(result["attachment_processing_status"], "success")
        self.assertEqual(result["verification_diagnostics"]["category"], "SUPPORTED")
        self.assertIn("favorite color is green", requests[2]["messages"][-1]["content"])
        self.assertNotIn(str(self.directory), str(requests))
        self.assertIsNotNone(result["research_diagnostics"])

    def test_attachment_is_snapshotted_once(self):
        attachment = Attachment.load(self.file)
        self.file.write_text("yellow", encoding="utf-8")
        self.assertIn(b"green", attachment.read_authorized())

    def test_invalid_file_rejected_before_model_call(self):
        self.file.write_bytes(b"invalid\x00text")
        with patch("openai.OpenAI") as client:
            with self.assertRaisesRegex(ValueError, "NUL"):
                QueryKestrel().ask("Read this file", self.file)
            client.return_value.chat.completions.create.assert_not_called()

    def test_omitted_tools_are_disabled_by_default(self):
        names = {tool["function"]["name"] for tool in schemas()}
        self.assertFalse(names & {"execute_python", "detect_birds_in_video", "recognize_chessboard"})
        self.assertTrue({"calculator", "search_sources", "planning_update"} <= names)

    def test_env_file_and_process_override(self):
        (self.directory / ".env").write_text("LLM_MODEL=other\nSECOND_PASS_MAX_STEPS=4\n")
        configure()
        self.assertEqual(os.environ["LLM_MODEL"], "local-test")
        self.assertEqual(os.environ["SECOND_PASS_MAX_STEPS"], "4")

    def test_different_vision_endpoint_requires_its_own_key(self):
        os.environ.update(VISION_BASE_URL="https://vision.invalid", VISION_MODEL="test")
        with self.assertRaisesRegex(ValueError, "VISION_API_KEY"):
            configure()

    def test_deepseek_fallback_key_is_scoped(self):
        del os.environ["LLM_API_KEY"]
        os.environ["DEEPSEEK_API_KEY"] = "synthetic"
        with self.assertRaisesRegex(ValueError, "LLM_API_KEY"):
            configure()
        os.environ["LLM_BASE_URL"] = "https://api.deepseek.com"
        configure()
        self.assertEqual(os.environ["LLM_API_KEY"], "synthetic")
