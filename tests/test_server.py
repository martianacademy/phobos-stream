"""Tests for FastAPI HTTP gateway endpoints and real MP4 video output."""

import base64
from pathlib import Path
from fastapi.testclient import TestClient
import pytest
from phobos_stream.server.app import create_app
from phobos_stream.storage.layout import ModelShardsManifest
from phobos_stream.types import BackendType


@pytest.fixture
def client(tmp_path: Path) -> TestClient:
    manifest = ModelShardsManifest(
        model_name="test-server-dit",
        architecture="wan2.1",
        num_blocks=2,
        hidden_size=64,
        allow_synthetic=True,
    )
    app = create_app(manifest=manifest, backend_type=BackendType.CPU, output_dir=tmp_path)
    return TestClient(app)


def test_health_endpoint(client: TestClient) -> None:
    res = client.get("/health")
    assert res.status_code == 200
    data = res.json()
    assert data["status"] == "healthy"
    assert data["architecture"] == "wan2.1"


def test_models_endpoint(client: TestClient) -> None:
    res = client.get("/v1/models")
    assert res.status_code == 200
    data = res.json()
    assert "data" in data
    model_ids = [m["id"] for m in data["data"]]
    assert "wan2.1" in model_ids
    assert "cogvideox" in model_ids


def test_image_generation_endpoint(client: TestClient) -> None:
    payload = {
        "prompt": "Cyberpunk city neon rain",
        "model": "flux",
        "size": "128x128",
        "steps": 2,
    }
    res = client.post("/v1/images/generations", json=payload)
    assert res.status_code == 200
    data = res.json()
    assert len(data["data"]) == 1
    assert data["data"][0]["b64_json"] is not None
    img_res = client.get(data["data"][0]["url"])
    assert img_res.status_code == 200
    assert img_res.content[:8] == b"\x89PNG\r\n\x1a\n"


def test_video_generation_endpoint_produces_real_mp4(client: TestClient) -> None:
    payload = {
        "prompt": "Soaring hawk over canyons",
        "model": "wan2.1",
        "height": 128,
        "width": 128,
        "num_frames": 5,
        "steps": 2,
    }
    res = client.post("/v1/videos/generations", json=payload)
    assert res.status_code == 200
    data = res.json()
    assert data["status"] == "completed"
    assert data["video_url"].endswith(".mp4")
    vid_res = client.get(data["video_url"])
    assert vid_res.status_code == 200
    assert b"ftyp" in vid_res.content[:32]


def test_server_accepts_cache_rel_l1_thresh_and_reports_skipped_steps(tmp_path: Path) -> None:
    manifest = ModelShardsManifest(
        model_name="test-server-fbcache",
        architecture="wan2.1",
        num_blocks=2,
        hidden_size=64,
        allow_synthetic=True,
    )
    app = create_app(
        manifest=manifest,
        backend_type=BackendType.CPU,
        output_dir=tmp_path,
        cache_rel_l1_thresh=0.12,
    )
    tc = TestClient(app)
    res = tc.post(
        "/v1/videos/generations",
        json={
            "prompt": "Martian rover dust storm",
            "model": "wan2.1",
            "height": 128,
            "width": 128,
            "num_frames": 5,
            "steps": 2,
            "cache_rel_l1_thresh": 0.15,
        },
    )
    assert res.status_code == 200
    body = res.json()
    assert body["status"] == "completed"
    assert "skipped_steps" in body


def _app_with_captured_configs(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, **kwargs: object) -> tuple:
    from phobos_stream.pipeline.stream_engine import PhobosStreamEngine

    manifest = ModelShardsManifest(
        model_name="secure", architecture="wan2.1", num_blocks=2, hidden_size=64, allow_synthetic=True
    )
    app = create_app(manifest=manifest, backend_type=BackendType.CPU, output_dir=tmp_path, **kwargs)
    seen: list = []

    def fake_generate(self: object, config: object, progress_callback: object = None) -> tuple:
        seen.append(config)
        raise RuntimeError("stop after validation")

    monkeypatch.setattr(PhobosStreamEngine, "generate", fake_generate)
    return TestClient(app), seen


@pytest.mark.parametrize("bad", ["http://169.254.169.254/latest", "https://example.com/a.png", "file:///etc/hosts", "/etc/hosts", "~/x.png", "a.png"])
def test_server_rejects_url_and_path_inputs_by_default(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, bad: str) -> None:
    client, seen = _app_with_captured_configs(tmp_path, monkeypatch)
    res = client.post("/v1/videos/generations", json={"prompt": "p", "model": "wan2.1", "input_image": bad})
    assert res.status_code == 400
    assert "input_image" in res.json()["detail"]
    assert seen == [], "rejected before any generation, fetch or file read"


def test_server_accepts_inline_images_and_never_treats_them_as_paths(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    client, seen = _app_with_captured_configs(tmp_path, monkeypatch)
    raw_b64 = base64.b64encode(b"\x89PNG fake image bytes").decode("ascii")
    for value in (raw_b64, f"data:image/png;base64,{raw_b64}"):
        client.post("/v1/videos/generations", json={"prompt": "p", "model": "wan2.1", "input_image": value})
        assert seen[-1].input_image.startswith("data:image/") and seen[-1].input_image.endswith(raw_b64)


def test_server_url_and_path_inputs_are_opt_in(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    client, seen = _app_with_captured_configs(tmp_path, monkeypatch, allow_url_and_path_inputs=True)
    client.post("/v1/videos/generations", json={"prompt": "p", "model": "wan2.1", "input_image": "/tmp/a.png"})
    assert seen[-1].input_image == "/tmp/a.png"


def test_server_cors_is_off_by_default_and_scoped_when_enabled(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    client, _ = _app_with_captured_configs(tmp_path, monkeypatch)
    headers = {"Origin": "https://evil.example"}
    assert "access-control-allow-origin" not in client.get("/health", headers=headers).headers
    client, _ = _app_with_captured_configs(tmp_path, monkeypatch, cors_origins=["https://my.app"])
    assert "access-control-allow-origin" not in client.get("/health", headers=headers).headers
    ok = client.get("/health", headers={"Origin": "https://my.app"}).headers
    assert ok["access-control-allow-origin"] == "https://my.app"
    assert "access-control-allow-credentials" not in ok


def test_cli_serve_binds_loopback_by_default() -> None:
    from phobos_stream.cli import serve

    defaults = {p.name: p.default for p in serve.params}
    assert defaults["host"] == "127.0.0.1"
    assert defaults["allow_url_and_path_inputs"] is False
