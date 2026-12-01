from fastapi.testclient import TestClient

from cortexlens.adapters.mock import MockAdapter
from cortexlens.server import create_app


def test_ws_stream():
    client = TestClient(create_app(MockAdapter(delay=0)))
    assert client.get("/").status_code == 200
    assert client.get("/api/info").json()["n_layers"] == 28
    with client.websocket_connect("/ws") as ws:
        assert ws.receive_json()["type"] == "model"
        ws.send_json({"type": "generate", "prompt": "hi", "max_new_tokens": 3})
        kinds = []
        while True:
            ev = ws.receive_json()
            kinds.append(ev["type"])
            if ev["type"] == "done":
                break
        assert kinds.count("step") == 3 and kinds[-2:] == ["model", "done"]
