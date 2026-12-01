from fastapi.testclient import TestClient

from lpr_app import api
from lpr_app.pipeline import Recognizer

client = TestClient(api.app)


class FakeEngine:
    def read_text(self, image_path) -> str:
        return "ab-123"


class BrokenEngine:
    def read_text(self, image_path) -> str:
        raise RuntimeError("Install optional vision dependencies")


def test_health() -> None:
    assert client.get("/health").json() == {"status": "ok"}


def test_recognize_ok(monkeypatch) -> None:
    monkeypatch.setattr(api, "recognizer", Recognizer(FakeEngine()))
    r = client.post("/recognize", files={"file": ("p.jpg", b"x", "image/jpeg")})
    assert r.status_code == 200
    assert r.json()["plate"] == "AB123"


def test_rejects_wrong_type() -> None:
    r = client.post("/recognize", files={"file": ("p.txt", b"x", "text/plain")})
    assert r.status_code == 415


def test_rejects_oversize(monkeypatch) -> None:
    monkeypatch.setattr(api, "MAX_UPLOAD_BYTES", 10)
    r = client.post("/recognize", files={"file": ("p.jpg", b"x" * 11, "image/jpeg")})
    assert r.status_code == 413


def test_missing_ocr_is_503(monkeypatch) -> None:
    monkeypatch.setattr(api, "recognizer", Recognizer(BrokenEngine()))
    r = client.post("/recognize", files={"file": ("p.jpg", b"x", "image/jpeg")})
    assert r.status_code == 503
