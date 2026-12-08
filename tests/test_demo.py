"""Regression coverage for policy discovery, the interactive CLI and local web demo."""

import json
import os
import shutil
import socket
import threading
import time
from pathlib import Path

import pytest

import evaluate
import run
from core import registry
from debug import storage
from debug.cli import run_debug_loop
from demo.cli import run_demo_loop
from demo.run_demo import parse_args
from demo.runner import DemoSession
from helpers.task_config import TaskConfig
from heuristics.llm_based import llm_based_function


@pytest.fixture
def web(tmp_path):
    pytest.importorskip("fastapi")
    pytest.importorskip("httpx")
    from demo.web.app import create_app

    return create_app(tmp_path)


@pytest.fixture
def client(web):
    from fastapi.testclient import TestClient

    with TestClient(web, base_url="http://127.0.0.1") as session:
        yield session


def test_history_is_explicit_only(monkeypatch, capsys):
    imported = []
    original = registry.importlib.import_module

    def track(name, *args, **kwargs):
        imported.append(name)
        return original(name, *args, **kwargs)

    monkeypatch.setattr(registry.importlib, "import_module", track)
    run.main(["--list"])
    names = {line.split()[0] for line in capsys.readouterr().out.splitlines() if line.strip()}
    assert {"destacking_on", "destacking_off", "llm_mixed", "first_fit"} <= names
    active = registry.build_registry()
    assert registry.HISTORICAL.keys().isdisjoint(names | active.keys())
    assert not set(imported) & {
        "heuristics.llm_archives." + m for m in registry.HISTORICAL.values()
    }
    for name in registry.HISTORICAL:
        assert registry.resolve_policy(name, active).name == name
        assert registry.reserved_name(name, active)
    assert (
        evaluate.select_policies("failed_one_fixed", "rigid", active)[0].name == "failed_one_fixed"
    )
    commands = iter(["start dumb", "list", "quit"])
    monkeypatch.setattr("builtins.input", lambda _: next(commands))
    run_debug_loop(run.parse_args(["--debug", "--debug_start", "test"]), active, registry.BUILTINS)
    output = capsys.readouterr().out
    assert "switched to: dumb" in output and "dumb" not in output.splitlines()


def test_feedback_uses_active_schema_and_saves_replayable_policy(monkeypatch, tmp_path):
    calls = []

    def respond(url, key, model, prompt):
        calls.append(prompt)
        return "def llm_policy(heur, obs):\n    return (0, 0, 0, 0, 0)"

    monkeypatch.setattr(llm_based_function, "call_llm", respond)
    monkeypatch.setenv("LLM_API_KEY", "offline-test")
    monkeypatch.setattr(storage, "archive_dir", lambda: str(tmp_path))
    session = DemoSession()
    session.set_capability("unstack", "on")
    session.set_capability("source", "live")
    session.set_capability("buffer", "full")
    assert session.revise("Keep the top flat.") == "queued" and not calls
    row = session.evaluate(seed=3, max_steps=1, video=False)
    assert row.scored and row.actual_policy == "llm_mixed" and row.n_boxes == 1
    assert "REMOVE" in calls[0] and "Keep the top flat." in calls[0] and "(20,)" in calls[0]
    assert session.revise("Reduce gaps.") == "ready" and len(calls) == 2
    with pytest.raises(ValueError, match="already"):
        session.save("failed_one_fixed")
    path = Path(session.save("my_revision"))
    assert path.is_file() and "mixed = True" in path.read_text()
    manifest = json.loads((tmp_path / "_manifest.json").read_text())
    assert manifest["archives"][0]["meta"]["task"]["buffer_size"] == 5
    session.set_capability("physics", "soft")
    with pytest.raises(ValueError, match="No generated"):
        session.save("stale")
    assert session.revise("Fresh context.") == "queued"
    assert TaskConfig.buffer_size == 1


def test_web_api_rejects_invalid_requests_and_foreign_origins(client, web, tmp_path):
    assert [route.path for route in web.routes].count("/api/logs") == 1
    assert client.get("/").status_code == 200
    assert client.get("/api/caps").json()["source"] == "archive"
    for endpoint in ("caps/unstack/other", "caps/unknown/on", "eval?seed=-1", "eval?max_steps=0"):
        assert client.post("/api/" + endpoint).status_code == 422
    assert client.post("/api/gen", data={"feedback": "test"}).status_code == 422
    assert client.post("/api/reset", headers={"Origin": "https://example.org"}).status_code == 403
    assert client.get("/api/caps", headers={"Host": "example.org"}).status_code == 400
    (tmp_path / "secret.txt").write_text("private")
    (tmp_path / "clip.mp4").write_bytes(b"sample")
    (tmp_path / "link.mp4").symlink_to(tmp_path / "secret.txt")
    assert client.get("/api/videos").json()["videos"] == ["clip.mp4"]
    assert client.get("/video_demo/secret.txt").status_code == 404
    assert client.get("/video_demo/link.mp4").status_code == 404
    assert client.get("/video_demo/clip.mp4").content == b"sample"


def test_live_fallback_is_visible_and_unscored(client, monkeypatch):
    monkeypatch.delenv("LLM_API_KEY", raising=False)
    monkeypatch.delenv("LLM_API_URL", raising=False)
    assert client.post("/api/caps/source/live").json()["policy"] == "llm_based"
    assert client.post("/api/caps/unstack/on").json()["policy"] == "llm_mixed"
    assert (
        client.post("/api/gen", data={"feedback": "Prefer hard supports."}).json()["status"]
        == "queued"
    )
    row = client.post("/api/eval?video=false&max_steps=1").json()
    assert row["fallback_reason"] == "missing_api_key" and not row["scored"]
    assert row["requested_policy"] == "llm_mixed" and row["actual_policy"] == "destacking_on"
    assert client.post("/api/reset").json()["unstack"] == "on"


@pytest.mark.parametrize("unstack,buffer,slots", [("on", "first", 1), ("off", "full", 5)])
def test_web_cli_and_batch_agree(client, unstack, buffer, slots, monkeypatch, capsys, tmp_path):
    policy = "destacking_" + unstack
    for key, value in (("physics", "soft"), ("buffer", buffer), ("unstack", unstack)):
        assert client.post(f"/api/caps/{key}/{value}").status_code == 200
    web_row = client.post("/api/eval?seed=17&max_steps=8&video=false").json()
    assert web_row["scored"] and web_row["settings"]["buffer_size"] == slots
    assert web_row["video"] is None and web_row["util"] > 0
    assert (web_row["removals"] > 0) == (unstack == "on")
    options = ["--soft", "--buffer_size", str(slots), "--max_steps", "8"]
    evaluate.main(
        [*options, "--heuristics", policy, "--seeds", "17", "--report_dir", str(tmp_path)]
    )
    batch_row = json.loads(next(tmp_path.glob("*.jsonl")).read_text())
    for key in ("seed", "actual_policy", "term", "scored", "util", "n_boxes", "steps", "removals"):
        assert web_row[key] == batch_row[key]
    args = [*options, "--seed", "17", "--no_video"]
    run.main(["--heuristic", policy, *args])
    cli_output = capsys.readouterr().out
    commands = iter([f"unstack {unstack}", "eval", "quit"])
    monkeypatch.setattr("builtins.input", lambda _: next(commands))
    run_demo_loop(parse_args(args))
    demo_output = capsys.readouterr().out
    for output in (cli_output, demo_output):
        assert f"util={web_row['util']:.6f}" in output
        for key in ("term", "n_boxes", "removals"):
            assert f"{key}={web_row[key]}" in output
    assert TaskConfig.buffer_size == 1


@pytest.mark.skipif(
    os.getenv("DEMO_BROWSER_TEST") != "1", reason="Requires Chrome and a display for MuJoCo"
)
def test_browser_runs_and_replays_real_episode(web):
    import uvicorn
    from playwright.sync_api import expect, sync_playwright

    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        url = f"http://127.0.0.1:{sock.getsockname()[1]}"
        server = uvicorn.Server(uvicorn.Config(web, log_level="warning"))
        thread = threading.Thread(target=server.run, kwargs={"sockets": [sock]}, daemon=True)
        thread.start()
        try:
            for _ in range(100):
                if server.started:
                    break
                time.sleep(0.05)
            assert server.started
            with sync_playwright() as playwright:
                browser = playwright.chromium.launch(executable_path=shutil.which("google-chrome"))
                page = browser.new_page(viewport={"width": 1280, "height": 900})
                errors = []
                page.on("pageerror", lambda exc: errors.append(str(exc)))
                page.goto(url)
                expect(page.locator("#policy")).to_have_text("destacking_off")
                page.get_by_role("button", name="Soft", exact=True).click()
                page.get_by_role("button", name="On", exact=True).click()
                expect(page.locator("#policy")).to_have_text("destacking_on")
                page.locator("#steps").fill("8")
                page.locator("#run").click()
                expect(page.locator("#result")).to_contain_text(
                    "Scored · destacking_on · soft", timeout=60000
                )
                expect(page.locator("#removals")).to_have_text("2")
                page.wait_for_function("document.querySelector('#player').readyState >= 2")
                expect(page.locator("#caption")).to_contain_text("Last episode")
                page.set_viewport_size({"width": 390, "height": 844})
                assert page.evaluate("document.documentElement.scrollWidth <= innerWidth")
                page.locator("#video").uncheck()
                page.get_by_role("button", name="Off", exact=True).click()
                expect(page.locator("#policy")).to_have_text("destacking_off")
                page.locator("#run").click()
                expect(page.locator("#result")).to_contain_text(
                    "Scored · destacking_off", timeout=30000
                )
                expect(page.locator("#player")).to_be_hidden()
                assert not errors
                browser.close()
        finally:
            server.should_exit = True
            thread.join(timeout=10)


def test_web_reports_current_protocol(client):
    assert client.get("/api/caps").json()["protocol"] == "pallet-v2"
    assert "dark boxes" in client.get("/").text
