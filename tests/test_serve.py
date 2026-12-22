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
