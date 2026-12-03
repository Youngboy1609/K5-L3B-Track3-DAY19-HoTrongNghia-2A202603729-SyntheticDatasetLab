import contextlib
import io
import json
import os
import tempfile
import unittest
import urllib.error
from pathlib import Path
from unittest.mock import patch

import run_lab


def provider_response(content, *, model="google/gemma-4-26b-a4b-it:free", response_id="resp-1"):
    return {
        "id": response_id,
        "model": model,
        "choices": [{"finish_reason": "stop", "message": {"role": "assistant", "content": content}}],
        "usage": {"prompt_tokens": 10, "completion_tokens": 5, "cost": 0},
    }


class FakeResponse:
    def __init__(self, payload, status=200, headers=None):
        self.payload = payload
        self.status = status
        self.headers = headers or {}

    def __enter__(self):
        return self

    def __exit__(self, *_args):
        return False

    def read(self):
        return json.dumps(self.payload).encode("utf-8")


class RunLabTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.cwd = Path(self.temp.name)
        self.old_cwd = Path.cwd()
        os.chdir(self.cwd)
        (self.cwd / ".env").write_text(
            "OPENROUTER_API_KEY=test-key\n"
            "OPENROUTER_MODEL=google/gemma-4-26b-a4b-it:free\n"
            "OPENROUTER_BASE_URL=https://openrouter.ai/api/v1\n",
            encoding="utf-8",
        )
        self.env_patch = patch.dict(os.environ, {
            "OPENROUTER_API_KEY": "environment-test-key",
            "OPENROUTER_MODEL": "google/gemma-4-26b-a4b-it:free",
            "OPENROUTER_BASE_URL": "https://openrouter.ai/api/v1",
        }, clear=True)
        self.env_patch.start()

    def tearDown(self):
        self.env_patch.stop()
        os.chdir(self.old_cwd)
        self.temp.cleanup()

    def invoke(self, *args):
        with contextlib.redirect_stdout(io.StringIO()):
            return run_lab.main(list(args))

    def test_generate_writes_attempt_rows_and_resumes_without_duplicate_work(self):
        output = self.cwd / "run.jsonl"
        empty_task = {"seed": 11, "difficulty": "easy", "slots": [], "staff": []}
        responses = [FakeResponse(provider_response('{"assignments": []}', response_id="r1")),
                     FakeResponse(provider_response("not json", response_id="r2"))]
        with patch("run_lab.urlopen", side_effect=responses) as post, patch("run_lab.time.sleep"), \
                patch("run_lab.make_task", return_value=empty_task):
            result = self.invoke("generate", "--output", str(output), "--seed", "11",
                                 "--tasks", "1", "--attempts", "2", "--difficulty", "mixed")
            self.assertEqual(result, 0)
            self.assertEqual(post.call_count, 2)
            first_request_body = json.loads(post.call_args_list[0].args[0].data)
            self.assertEqual(first_request_body["model"], "google/gemma-4-26b-a4b-it:free")
            self.assertEqual(first_request_body["response_format"], {"type": "json_object"})
            self.assertFalse(first_request_body.get("stream", False))
            rows = [json.loads(line) for line in output.read_text(encoding="utf-8").splitlines()]
            self.assertEqual(len(rows), 2)
            self.assertTrue(rows[0]["id"])
            self.assertEqual(rows[0]["task"]["difficulty"], "easy")
            self.assertEqual(rows[0]["verdict"], "PASS")
            self.assertEqual(rows[1]["verdict"], "FAIL")
            self.assertEqual(rows[0]["model_returned"], "google/gemma-4-26b-a4b-it:free")
            self.assertEqual(rows[0]["response_id"], "r1")
            self.assertIn("usage", rows[0])

        with patch("run_lab.urlopen") as post, patch("run_lab.time.sleep"), \
                patch("run_lab.make_task", return_value=empty_task):
            self.assertEqual(self.invoke("generate", "--output", str(output), "--seed", "11",
                                         "--tasks", "1", "--attempts", "2", "--difficulty", "mixed"), 0)
            post.assert_not_called()
        self.assertEqual(len(output.read_text(encoding="utf-8").splitlines()), 2)

    def test_verify_regrades_offline_and_writes_only_passing_rows_safely(self):
        source = self.cwd / "source.jsonl"
        accepted = self.cwd / "accepted.jsonl"
        task = {"seed": 1, "difficulty": "easy", "slots": [], "staff": []}
        rows = [
            {"id": "a", "task": task, "raw": '{"assignments": []}', "verdict": "PASS", "reason": "ok"},
            {"id": "b", "task": task, "raw": "bad", "verdict": "FAIL", "reason": "invalid_json"},
            {"id": "c", "task": task, "verdict": "ERROR", "reason": "daily_limit"},
        ]
        source.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
        with patch("run_lab.urlopen") as post:
            self.assertEqual(self.invoke("verify", "--input", str(source), "--accepted", str(accepted)), 0)
            post.assert_not_called()
        stored = [json.loads(line) for line in accepted.read_text(encoding="utf-8").splitlines()]
        self.assertEqual([row["id"] for row in stored], ["a"])
        self.assertEqual(stored[0]["verdict"], "PASS")

    def test_verify_rejects_stored_verdict_or_reason_that_disagrees_with_regrade(self):
        source = self.cwd / "inconsistent.jsonl"
        row = {"id": "x", "task": {"seed": 1, "difficulty": "easy", "slots": [], "staff": []},
               "raw": "{}", "verdict": "PASS", "reason": "wrong_reason"}
        source.write_text(json.dumps(row) + "\n", encoding="utf-8")
        self.assertNotEqual(self.invoke("verify", "--input", str(source)), 0)

    def test_rejects_existing_output_with_incompatible_run_configuration(self):
        output = self.cwd / "run.jsonl"
        output.write_text(json.dumps({"id": "old", "seed": 22, "tasks": 4, "attempts": 1}) + "\n", encoding="utf-8")
        with patch("run_lab.urlopen") as post:
            result = self.invoke("generate", "--output", str(output), "--seed", "22",
                                 "--tasks", "1", "--attempts", "1", "--difficulty", "easy")
        self.assertNotEqual(result, 0)
        post.assert_not_called()
        self.assertIn('"tasks": 4', output.read_text(encoding="utf-8"))

    def test_rejects_duplicate_ids_and_accepted_path_equal_to_input(self):
        source = self.cwd / "source.jsonl"
        row = {"id": "dup", "task": {"seed": 1, "difficulty": "easy", "slots": [], "staff": []},
               "raw": '{"assignments": []}', "verdict": "PASS", "reason": "ok"}
        source.write_text(json.dumps(row) + "\n", encoding="utf-8")
        error = io.StringIO()
        with contextlib.redirect_stderr(error):
            self.assertNotEqual(self.invoke("verify", "--input", str(source), "--accepted", str(source)), 0)
        self.assertIn("accepted output must differ from input", error.getvalue())

        source.write_text(json.dumps(row) + "\n" + json.dumps(row) + "\n", encoding="utf-8")
        error = io.StringIO()
        with contextlib.redirect_stderr(error):
            self.assertNotEqual(self.invoke("verify", "--input", str(source)), 0)
        self.assertIn("duplicate ID", error.getvalue())
        distinct = self.cwd / "copy.jsonl"
        distinct.write_text(source.read_text(encoding="utf-8"), encoding="utf-8")
        error = io.StringIO()
        with contextlib.redirect_stderr(error):
            self.assertNotEqual(self.invoke("verify", "--input", str(distinct)), 0)
        self.assertIn("duplicate ID", error.getvalue())

    def test_requires_free_model_and_trusted_https_base_url(self):
        output = self.cwd / "run.jsonl"
        with patch.dict(os.environ, {"OPENROUTER_MODEL": "paid/model"}), patch("run_lab.urlopen") as post:
            self.assertNotEqual(self.invoke("generate", "--output", str(output), "--seed", "2",
                                            "--tasks", "1", "--attempts", "1"), 0)
            post.assert_not_called()
        with patch.dict(os.environ, {"OPENROUTER_BASE_URL": "http://localhost:8080"}), patch("run_lab.urlopen") as post:
            self.assertNotEqual(self.invoke("generate", "--output", str(output), "--seed", "2",
                                            "--tasks", "1", "--attempts", "1"), 0)
            post.assert_not_called()

    def test_retries_one_transient_http_error_and_records_request_count(self):
        output = self.cwd / "retry.jsonl"
        task = {"seed": 3, "difficulty": "easy", "slots": [], "staff": []}
        transient = urllib.error.HTTPError(
            "https://openrouter.ai/api/v1/chat/completions", 503, "unavailable",
            {"Retry-After": "2"}, io.BytesIO(b"provider detail must not be logged"),
        )
        sleeps = []
        with patch("run_lab.urlopen", side_effect=[transient, FakeResponse(provider_response('{"assignments": []}'))]) as post, \
                patch("run_lab.time.sleep", side_effect=sleeps.append), patch("run_lab.make_task", return_value=task):
            self.assertEqual(self.invoke("generate", "--output", str(output), "--seed", "3",
                                         "--tasks", "1", "--attempts", "1", "--difficulty", "easy"), 0)
        row = json.loads(output.read_text(encoding="utf-8"))
        self.assertEqual(post.call_count, 2)
        self.assertEqual(row["http_requests"], 2)
        self.assertEqual(row["verdict"], "PASS")
        self.assertTrue(any(delay == 2.0 for delay in sleeps))
        self.assertNotIn("provider detail", output.read_text(encoding="utf-8"))

    def test_daily_limit_stops_without_marking_unattempted_rows_as_errors(self):
        output = self.cwd / "limit.jsonl"
        task = {"seed": 4, "difficulty": "easy", "slots": [], "staff": []}
        limited = urllib.error.HTTPError(
            "https://openrouter.ai/api/v1/chat/completions", 429, "limited", {},
            io.BytesIO(b"free-models-per-day quota exhausted; private detail"),
        )
        with patch("run_lab.urlopen", side_effect=limited) as post, patch("run_lab.time.sleep"), \
                patch("run_lab.make_task", return_value=task):
            self.assertEqual(self.invoke("generate", "--output", str(output), "--seed", "4",
                                         "--tasks", "3", "--attempts", "2"), 0)
        rows = [json.loads(line) for line in output.read_text(encoding="utf-8").splitlines()]
        self.assertEqual(post.call_count, 1)
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0]["verdict"], "ERROR")
        self.assertEqual(rows[0]["reason"], "daily_limit")
        self.assertEqual(rows[0]["http_requests"], 1)
        self.assertNotIn("private detail", output.read_text(encoding="utf-8"))


if __name__ == "__main__":
    unittest.main()
