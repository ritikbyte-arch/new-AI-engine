"""The gate in front of a model served on a rented GPU."""

import threading
import urllib.error
import urllib.request
from http.server import ThreadingHTTPServer

import pytest


def test_importing_the_serving_script_starts_nothing_and_takes_the_given_key(monkeypatch) -> None:
    monkeypatch.setenv("HIS_LOCAL_KEY", "test-key-123")
    import importlib

    import training.colab_serve as serve

    serve = importlib.reload(serve)
    assert serve.KEY == "test-key-123"

    server = ThreadingHTTPServer(("127.0.0.1", 0), serve.Gate)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        base = f"http://127.0.0.1:{server.server_address[1]}"
        with pytest.raises(urllib.error.HTTPError) as refused:
            urllib.request.urlopen(base + "/v1/models", timeout=5)
        assert refused.value.code == 401
        other = urllib.request.Request(base + "/api/delete", headers={"Authorization": "Bearer test-key-123"})
        with pytest.raises(urllib.error.HTTPError) as hidden:
            urllib.request.urlopen(other, timeout=5)
        assert hidden.value.code == 404
    finally:
        server.shutdown()
        server.server_close()


@pytest.fixture
def serve(monkeypatch):
    monkeypatch.setenv("HIS_LOCAL_KEY", "test-key-123")
    import importlib

    import training.colab_serve as module

    return importlib.reload(module)


def test_the_cpu_limit_of_the_notebook_is_used_not_the_whole_machine(serve, tmp_path) -> None:
    old, new, free = tmp_path / "v1", tmp_path / "v2", tmp_path / "free"
    (old / "cpu").mkdir(parents=True)
    (old / "cpu" / "cpu.cfs_quota_us").write_text("300000\n")
    (old / "cpu" / "cpu.cfs_period_us").write_text("100000\n")
    new.mkdir()
    (new / "cpu.max").write_text("150000 100000\n")
    free.mkdir()
    (free / "cpu.max").write_text("max 100000\n")
    assert serve.cpu_limit(old) == 3
    assert serve.cpu_limit(new) == 1
    assert serve.cpu_limit(free) is None
    assert serve.cpu_limit(tmp_path / "missing") is None


def test_the_recipe_takes_our_model_and_the_thread_count(serve) -> None:
    base = 'FROM /blobs/sha256-abc\nTEMPLATE """hello"""\nPARAMETER stop <|eot_id|>\n'
    assert serve.recipe(base, "/home/me/his.gguf", 3) == (
        'FROM /home/me/his.gguf\nTEMPLATE """hello"""\nPARAMETER stop <|eot_id|>\nPARAMETER num_thread 3\n'
    )
    assert "num_thread" not in serve.recipe(base, "/home/me/his.gguf", None)


def test_the_key_stays_the_same_after_a_restart(serve, tmp_path) -> None:
    first = serve.saved_key(tmp_path / "his" / "key")
    assert len(first) >= 32
    assert serve.saved_key(tmp_path / "his" / "key") == first


def test_graphics_card_files_are_not_unpacked(serve) -> None:
    assert serve.wanted("bin/ollama") and serve.wanted("lib/ollama/libggml-cpu-haswell.so")
    assert not serve.wanted("lib/ollama/cuda_v13/libggml-cuda.so")
    assert not serve.wanted("./lib/ollama/mlx_cuda_v13/libmlx.so")


@pytest.mark.parametrize("asked", ['{"messages": []}', '{"stream": true}'])
def test_a_slow_answer_sends_something_early_so_the_tunnel_does_not_cut_it(serve, monkeypatch, asked) -> None:
    import json
    import time
    from http.server import BaseHTTPRequestHandler

    said = b'data: {"a": 1}\n\n' if "stream" in asked else b'{"a": 1}'

    class Slow(BaseHTTPRequestHandler):
        def do_POST(self) -> None:
            self.rfile.read(int(self.headers["Content-Length"]))
            time.sleep(0.6)
            self.send_response(200)
            self.end_headers()
            self.wfile.write(said)

        def log_message(self, *args: object) -> None:
            return

    servers = [ThreadingHTTPServer(("127.0.0.1", 0), kind) for kind in (Slow, serve.Gate)]
    for server in servers:
        threading.Thread(target=server.serve_forever, daemon=True).start()
    monkeypatch.setattr(serve, "OLLAMA", f"http://127.0.0.1:{servers[0].server_address[1]}")
    monkeypatch.setattr(serve, "QUIET_SECONDS", 0.1)
    try:
        request = urllib.request.Request(
            f"http://127.0.0.1:{servers[1].server_address[1]}/v1/chat/completions",
            data=asked.encode(),
            headers={"Authorization": "Bearer test-key-123"},
        )
        began = time.monotonic()
        with urllib.request.urlopen(request, timeout=5) as reply:
            first = reply.read(1)
            early = time.monotonic() - began
            whole = first + reply.read()
        assert first == b"\n" and early < 0.5
        assert whole.strip() == said.strip()
        if "stream" not in asked:
            assert json.loads(whole) == {"a": 1}
            assert reply.headers["Content-Type"] == "application/json"
        else:
            assert reply.headers["Content-Type"] == "text/event-stream"
    finally:
        for server in servers:
            server.shutdown()
            server.server_close()


def test_a_model_that_is_down_gives_an_error_and_does_not_hang(serve, monkeypatch) -> None:
    monkeypatch.setattr(serve, "OLLAMA", "http://127.0.0.1:9")
    server = ThreadingHTTPServer(("127.0.0.1", 0), serve.Gate)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        request = urllib.request.Request(
            f"http://127.0.0.1:{server.server_address[1]}/v1/models", headers={"Authorization": "Bearer test-key-123"}
        )
        with pytest.raises(urllib.error.HTTPError) as down:
            urllib.request.urlopen(request, timeout=10)
        assert down.value.code == 502
    finally:
        server.shutdown()
        server.server_close()


# ---------------------------------------------------------------- choosing which model the notebook serves


def test_a_public_model_is_served_under_the_same_name(monkeypatch) -> None:
    import importlib

    import training.colab_serve as module

    monkeypatch.setenv("HIS_LOCAL_KEY", "test-key-123")
    monkeypatch.setenv("HIS_MODEL_BASE", "qwen3.5:9b")
    serve = importlib.reload(module)
    assert serve.NAME == "his-llama"  # AI Admin needs no change when the model changes
    assert serve.public_recipe("qwen3.5:9b", None) == "FROM qwen3.5:9b\n"
    assert serve.public_recipe("qwen3.5:9b", 3) == "FROM qwen3.5:9b\nPARAMETER num_thread 3\n"


def test_our_own_file_can_be_picked_by_name(serve, tmp_path) -> None:
    for name in ("his-llama-v41.gguf", "his-llama-v5.gguf"):
        (tmp_path / name).write_bytes(b"x")
    found = serve.find_gguf((str(tmp_path / "*.gguf"),), "v41")
    assert found.endswith("his-llama-v41.gguf")
    assert serve.find_gguf((str(tmp_path / "*.gguf"),), "").endswith("his-llama-v5.gguf")
    with pytest.raises(SystemExit, match="v9"):
        serve.find_gguf((str(tmp_path / "*.gguf"),), "v9")


def test_thinking_is_switched_off_only_for_chat_questions_and_only_when_asked(serve, monkeypatch) -> None:
    import json

    asked = json.dumps({"model": "his-llama", "messages": []}).encode()
    assert serve.without_thinking("/v1/chat/completions", asked) == asked
    monkeypatch.setattr(serve, "NO_THINKING", True)
    assert json.loads(serve.without_thinking("/v1/chat/completions", asked))["reasoning_effort"] == "none"
    assert serve.without_thinking("/v1/models", None) is None
    assert serve.without_thinking("/v1/chat/completions", b"not json") == b"not json"
