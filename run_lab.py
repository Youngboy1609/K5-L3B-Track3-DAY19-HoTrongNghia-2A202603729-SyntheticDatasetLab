"""Generate and re-grade synthetic cafe shift assignments with OpenRouter."""

import argparse
import datetime as _datetime
import json
import os
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
import uuid
from pathlib import Path

from environment import make_task, render_prompt, verify


DEFAULT_MODEL = "google/gemma-4-26b-a4b-it:free"
DEFAULT_BASE_URL = "https://openrouter.ai/api/v1"
REQUEST_TIMEOUT = 45
MIN_REQUEST_GAP = 3.1
MAX_TRANSIENT_RETRIES = 1
MAX_RETRY_AFTER_SECONDS = 30
_RECOGNIZED_ENV = ("OPENROUTER_API_KEY", "OPENROUTER_MODEL", "OPENROUTER_BASE_URL")
_TRUSTED_BASE_URL = "https://openrouter.ai/api/v1"
_NAMESPACE = uuid.UUID("a92a5ed0-1fa9-5caf-89d4-8517aa1a43e6")

# Kept as a module-level name so request behavior can be tested without network access.
urlopen = urllib.request.urlopen


class LabError(Exception):
    """Expected user or provider error safe to display without secret details."""

    def __init__(self, message, http_requests=0):
        super().__init__(message)
        self.http_requests = http_requests


def _load_config():
    values = {}
    dotenv = Path.cwd() / ".env"
    if dotenv.is_file():
        for line in dotenv.read_text(encoding="utf-8-sig").splitlines():
            item = line.strip()
            if not item or item.startswith("#"):
                continue
            if item.startswith("export "):
                item = item[7:].lstrip()
            name, sep, value = item.partition("=")
            name = name.strip()
            if sep and name in _RECOGNIZED_ENV:
                value = value.strip()
                if len(value) >= 2 and value[0] == value[-1] and value[0] in "\"'":
                    value = value[1:-1]
                values[name] = value
    for name in _RECOGNIZED_ENV:
        if name in os.environ:
            values[name] = os.environ[name]

    api_key = values.get("OPENROUTER_API_KEY", "").strip()
    model = values.get("OPENROUTER_MODEL", DEFAULT_MODEL).strip() or DEFAULT_MODEL
    base_url = values.get("OPENROUTER_BASE_URL", _TRUSTED_BASE_URL).strip().rstrip("/")
    if not api_key:
        raise LabError("missing OPENROUTER_API_KEY")
    if not model.endswith(":free"):
        raise LabError("model must use a :free model identifier")
    parsed = urllib.parse.urlsplit(base_url)
    if (base_url != _TRUSTED_BASE_URL or parsed.scheme != "https"
            or parsed.hostname != "openrouter.ai" or parsed.username or parsed.password):
        raise LabError("base URL must be the trusted OpenRouter HTTPS endpoint")
    return {"api_key": api_key, "model": model, "base_url": base_url}


def _canonical_json(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def _safe_path(path):
    return Path(path).expanduser().resolve()


def _load_jsonl(path):
    records = []
    if not path.exists():
        return records
    try:
        with path.open("r", encoding="utf-8") as handle:
            for line_number, line in enumerate(handle, 1):
                if not line.strip():
                    raise LabError("corrupt JSONL: blank row at line %d" % line_number)
                try:
                    row = json.loads(line)
                except (ValueError, json.JSONDecodeError):
                    raise LabError("corrupt JSONL at line %d" % line_number) from None
                if not isinstance(row, dict):
                    raise LabError("corrupt JSONL at line %d" % line_number)
                records.append(row)
    except OSError:
        raise LabError("could not read input file") from None
    return records


def _append_record(path, record):
    try:
        with path.open("a", encoding="utf-8", newline="\n") as handle:
            handle.write(_canonical_json(record) + "\n")
            handle.flush()
            os.fsync(handle.fileno())
    except OSError:
        raise LabError("could not write output file") from None


def _retry_after_seconds(value):
    if value is None:
        return 0
    try:
        return max(0.0, float(value))
    except (TypeError, ValueError):
        try:
            target = _datetime.datetime.strptime(value, "%a, %d %b %Y %H:%M:%S GMT")
            return max(0.0, (target - _datetime.datetime.utcnow()).total_seconds())
        except (TypeError, ValueError):
            return 0


def _daily_limit(body):
    lowered = body.decode("utf-8", "replace").lower() if isinstance(body, bytes) else str(body).lower()
    return (("daily" in lowered and ("limit" in lowered or "quota" in lowered))
            or "free-models-per-day" in lowered or "daily_limit" in lowered)


def _post_completion(config, prompt, request_starts, request_log):
    """Return payload and HTTP request count, retrying at most one transient response."""
    body = {
        "model": config["model"],
        "messages": [{"role": "user", "content": prompt}],
        "response_format": {"type": "json_object"},
        "stream": False,
        "reasoning": {"enabled": False},
    }
    request_body = json.dumps(body, ensure_ascii=False).encode("utf-8")
    request = urllib.request.Request(
        config["base_url"] + "/chat/completions",
        data=request_body,
        headers={"Authorization": "Bearer " + config["api_key"],
                 "Content-Type": "application/json", "Accept": "application/json"},
        method="POST",
    )
    http_requests = 0
    for retry in range(MAX_TRANSIENT_RETRIES + 1):
        now = time.monotonic()
        if request_starts[0] is not None:
            time.sleep(max(0.0, MIN_REQUEST_GAP - (now - request_starts[0])))
        request_starts[0] = time.monotonic()
        http_requests += 1
        try:
            with urlopen(request, timeout=REQUEST_TIMEOUT) as response:
                response_data = response.read()
                status = getattr(response, "status", 200)
            event = {"status": status}
            request_log.append(event)
            try:
                payload = json.loads(response_data.decode("utf-8"))
            except (UnicodeError, ValueError, json.JSONDecodeError):
                raise LabError("provider returned an invalid response", http_requests) from None
            if not isinstance(payload, dict):
                raise LabError("provider returned an invalid response", http_requests)
            choices = payload.get("choices")
            choice = choices[0] if isinstance(choices, list) and choices and isinstance(choices[0], dict) else {}
            event.update({"response_id": payload.get("id"), "model_returned": payload.get("model"),
                          "finish_reason": choice.get("finish_reason")})
            return payload, http_requests, request_log
        except urllib.error.HTTPError as exc:
            status = exc.code
            request_log.append({"status": status})
            headers = exc.headers or {}
            try:
                error_body = exc.read()
            except Exception:
                error_body = b""
            if status == 429 and _daily_limit(error_body):
                raise LabError("daily_limit", http_requests) from None
            if (status == 429 or 500 <= status <= 599) and retry < MAX_TRANSIENT_RETRIES:
                delay = _retry_after_seconds(headers.get("Retry-After"))
                if delay:
                    time.sleep(min(delay, MAX_RETRY_AFTER_SECONDS))
                continue
            if status in (401, 403):
                raise LabError("provider authentication failed", http_requests) from None
            if status == 429:
                raise LabError("provider rate limit reached", http_requests) from None
            if 500 <= status <= 599:
                raise LabError("provider temporarily unavailable", http_requests) from None
            raise LabError("provider rejected the request (HTTP %d)" % status, http_requests) from None
        except (urllib.error.URLError, TimeoutError, OSError):
            request_log.append({"status": None})
            raise LabError("provider request failed", http_requests) from None
    raise LabError("provider request failed", http_requests)


def _extract_content(payload):
    choices = payload.get("choices")
    if not isinstance(choices, list) or not choices or not isinstance(choices[0], dict):
        raise LabError("provider returned an invalid response")
    message = choices[0].get("message")
    if not isinstance(message, dict) or not isinstance(message.get("content"), str):
        raise LabError("provider returned no text content")
    if not message["content"].strip():
        raise LabError("provider returned no text content")
    return message["content"], choices[0].get("finish_reason")


def _attempt_id(run_config, task_index, attempt):
    key = _canonical_json([run_config, task_index, attempt])
    return str(uuid.uuid5(_NAMESPACE, key))


def _generate(args):
    config = _load_config()
    output = _safe_path(args.output)
    if output.exists() and not output.is_file():
        raise LabError("output path is not a file")
    output.parent.mkdir(parents=True, exist_ok=True)
    run_config = {"seed": args.seed, "tasks": args.tasks, "attempts": args.attempts,
                  "difficulty": args.difficulty, "model": config["model"],
                  "base_url": config["base_url"]}
    previous = _load_jsonl(output)
    completed = set()
    seen_ids = set()
    for row in previous:
        record_config = row.get("run_config")
        if not isinstance(record_config, dict) or record_config != run_config:
            raise LabError("existing output has a different or missing run configuration")
        row_id = row.get("id")
        key = row.get("task_index"), row.get("attempt")
        if (not isinstance(row_id, str) or row_id in seen_ids
                or not isinstance(key[0], int) or not isinstance(key[1], int)
                or not 0 <= key[0] < args.tasks or not 1 <= key[1] <= args.attempts
                or key in completed or row.get("verdict") not in ("PASS", "FAIL", "ERROR")):
            raise LabError("existing output contains inconsistent or duplicate records")
        seen_ids.add(row_id)
        completed.add(key)

    request_starts = [None]
    stopped_for_daily_limit = False
    fatal_error = False
    for task_index in range(args.tasks):
        if args.difficulty == "mixed":
            difficulty = ("easy", "medium", "hard")[task_index % 3]
        else:
            difficulty = args.difficulty
        task = make_task(args.seed + task_index, difficulty)
        prompt = render_prompt(task)
        for attempt in range(1, args.attempts + 1):
            if (task_index, attempt) in completed:
                continue
            record = {
                "id": _attempt_id(run_config, task_index, attempt),
                "run_config": run_config,
                "task_index": task_index,
                "task": task,
                "prompt": prompt,
                "attempt": attempt,
                "model_requested": config["model"],
                "http_requests": 0,
                "request_log": [],
            }
            count = 0
            try:
                payload, count, request_log = _post_completion(config, prompt, request_starts, record["request_log"])
                record["http_requests"] = count
                record["request_log"] = request_log
                raw, finish_reason = _extract_content(payload)
                record.update({"raw": raw, "model_returned": payload.get("model"),
                               "response_id": payload.get("id"), "finish_reason": finish_reason})
                if "usage" in payload:
                    record["usage"] = payload["usage"]
                passed, reason = verify(task, raw)
                record.update({"verdict": "PASS" if passed else "FAIL", "reason": reason})
            except LabError as exc:
                record.update({"verdict": "ERROR", "reason": str(exc),
                               "http_requests": max(count, exc.http_requests)})
                if str(exc) == "daily_limit":
                    stopped_for_daily_limit = True
                elif str(exc) in ("provider authentication failed", "provider rejected the request (HTTP 400)",
                                   "provider rejected the request (HTTP 404)"):
                    fatal_error = True
            _append_record(output, record)
            completed.add((task_index, attempt))
            print("task %d/%d attempt %d: %s (%s)" % (
                task_index + 1, args.tasks, attempt, record["verdict"], record["reason"]))
            if stopped_for_daily_limit or fatal_error:
                break
        if stopped_for_daily_limit or fatal_error:
            break

    final_rows = _load_jsonl(output)
    counts = {verdict: sum(1 for row in final_rows if row.get("verdict") == verdict)
              for verdict in ("PASS", "FAIL", "ERROR")}
    generated = counts["PASS"] + counts["FAIL"]
    rate = 100.0 * counts["PASS"] / generated if generated else 0.0
    rate_text = "%.1f%%" % rate if generated else "n/a"
    print("attempts=%d generated=%d kept=%d rejected=%d runtime_errors=%d pass_rate=%s" % (
        len(final_rows), generated, counts["PASS"], counts["FAIL"], counts["ERROR"], rate_text))
    if stopped_for_daily_limit:
        print("Stopped after provider daily limit; existing output is preserved and resumable.")
    return 1 if fatal_error else 0


def _verify(args):
    source = _safe_path(args.input)
    if not source.is_file():
        raise LabError("input file does not exist")
    records = _load_jsonl(source)
    ids = set()
    checked = []
    for index, row in enumerate(records, 1):
        row_id = row.get("id")
        task = row.get("task")
        raw = row.get("raw")
        if (not isinstance(row_id, str) or not row_id or row_id in ids
                or not isinstance(task, dict)):
            raise LabError("input contains a missing field or duplicate ID at line %d" % index)
        ids.add(row_id)
        if row.get("verdict") == "ERROR":
            if not isinstance(row.get("reason"), str):
                raise LabError("input contains an invalid ERROR record at line %d" % index)
            checked.append(dict(row))
            continue
        if not isinstance(raw, str):
            raise LabError("input contains a missing field at line %d" % index)
        try:
            passed, reason = verify(task, raw)
        except (KeyError, TypeError, ValueError):
            passed, reason = False, "invalid_task"
        expected_verdict = "PASS" if passed else "FAIL"
        if row.get("verdict") != expected_verdict or row.get("reason") != reason:
            raise LabError("stored verdict or reason disagrees with regrade at line %d" % index)
        updated = dict(row)
        checked.append(updated)

    if args.accepted:
        accepted_path = _safe_path(args.accepted)
        if accepted_path == source:
            raise LabError("accepted output must differ from input")
        if accepted_path.exists():
            raise LabError("accepted output already exists; refusing to overwrite it")
        accepted_path.parent.mkdir(parents=True, exist_ok=True)
        passing = [row for row in checked if row["verdict"] == "PASS"]
        try:
            with accepted_path.open("x", encoding="utf-8", newline="\n") as handle:
                for row in passing:
                    handle.write(_canonical_json(row) + "\n")
                handle.flush()
                os.fsync(handle.fileno())
        except OSError:
            raise LabError("could not write accepted output") from None

    counts = {verdict: sum(1 for row in checked if row["verdict"] == verdict)
              for verdict in ("PASS", "FAIL", "ERROR")}
    generated = counts["PASS"] + counts["FAIL"]
    rate = 100.0 * counts["PASS"] / generated if generated else 0.0
    kept = counts["PASS"]
    rate_text = "%.1f%%" % rate if generated else "n/a"
    print("attempts=%d generated=%d kept=%d rejected=%d runtime_errors=%d pass_rate=%s" % (
        len(checked), generated, kept, counts["FAIL"], counts["ERROR"], rate_text))
    reasons = {}
    for row in checked:
        reasons[row["reason"]] = reasons.get(row["reason"], 0) + 1
    if reasons:
        print("reasons=" + _canonical_json(reasons))
    return 0


def _positive_int(value):
    try:
        parsed = int(value)
    except ValueError:
        raise argparse.ArgumentTypeError("must be an integer") from None
    if parsed <= 0:
        raise argparse.ArgumentTypeError("must be greater than zero")
    return parsed


def build_parser():
    parser = argparse.ArgumentParser(description="Generate and verify cafe shift datasets")
    subparsers = parser.add_subparsers(dest="command", required=True)
    generate = subparsers.add_parser("generate", help="generate model attempts")
    generate.add_argument("--output", required=True)
    generate.add_argument("--seed", type=int, required=True)
    generate.add_argument("--tasks", type=_positive_int, required=True)
    generate.add_argument("--attempts", type=_positive_int, required=True)
    generate.add_argument("--difficulty", choices=("mixed", "easy", "medium", "hard"), default="mixed")
    verify_parser = subparsers.add_parser("verify", help="re-grade saved attempts offline")
    verify_parser.add_argument("--input", required=True)
    verify_parser.add_argument("--accepted")
    return parser


def main(argv=None):
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        if args.command == "generate":
            return _generate(args)
        return _verify(args)
    except LabError as exc:
        print("error: " + str(exc), file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
