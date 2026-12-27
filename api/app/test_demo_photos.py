"""写真のデモと、写真が使えないときの図形への切り替え。"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from PIL import Image

from app.test_demo_api import _make_client


def _write_photos(root: Path, count: int = 3) -> None:
    (root / "images").mkdir(parents=True)
    entries = []
    for i in range(count):
        path = root / "images" / f"photo_{i}.jpg"
        Image.new("RGB", (32, 24), (i * 40, 80, 120)).save(path)
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        entries.append({"filename": path.name, "sha256": digest})
    (root / "manifest.json").write_text(json.dumps(entries), encoding="utf-8")


@pytest.fixture
def photos(monkeypatch, tmp_path: Path) -> Path:
    root = tmp_path / "photos"
    monkeypatch.setenv("XIMA_DEMO_PHOTOS_DIR", str(root))
    _write_photos(root)
    return root


@pytest.fixture
def client(monkeypatch, tmp_path: Path) -> TestClient:
    return _make_client(tmp_path, monkeypatch)


def test_uses_photos_when_available(client, photos, tmp_path: Path) -> None:
    body = client.post("/demo").json()

    assert body["kind"] == "photos"
    assert body["images"] == 3
    assert body["images_per_class"] is None
    assert body["classes"] == ["主画像向け", "細部紹介向け", "今回使わない"]

    ws_dir = tmp_path / body["workspace"]
    # ラベル別のフォルダに分けない（分けると答えが見える）
    assert len(list((ws_dir / "source_images").glob("*.jpg"))) == 3
    schema_path = (
        ws_dir / "experiments" / body["experiment"] / "label_input/label_schema.json"
    )
    heads = {
        h["id"]: h for h in json.loads(schema_path.read_text(encoding="utf-8"))["heads"]
    }
    assert heads["usage"]["classes"] == body["classes"]
    assert "split" in heads


def _remove_all(root: Path) -> None:
    (root / "manifest.json").unlink()


def _remove_one(root: Path) -> None:
    (root / "images/photo_1.jpg").unlink()


def _corrupt_one(root: Path) -> None:
    (root / "images/photo_1.jpg").write_bytes(b"broken")


def _corrupt_manifest(root: Path) -> None:
    (root / "manifest.json").write_text("{", encoding="utf-8")


def _escape_directory(root: Path) -> None:
    outside = root / "secret.jpg"
    outside.write_bytes(b"x")
    entry = {"filename": "../secret.jpg", "sha256": hashlib.sha256(b"x").hexdigest()}
    (root / "manifest.json").write_text(json.dumps([entry]), encoding="utf-8")


@pytest.mark.parametrize(
    "damage",
    [_remove_all, _remove_one, _corrupt_one, _corrupt_manifest, _escape_directory],
)
def test_falls_back_to_shapes(client, photos, damage) -> None:
    damage(photos)

    res = client.post("/demo")

    assert res.status_code == 200
    assert res.json()["kind"] == "shapes"
    assert res.json()["images"] == 36


def test_images_per_class_means_shapes(client, photos) -> None:
    body = client.post("/demo", params={"images_per_class": 1}).json()

    assert body["kind"] == "shapes"
    assert body["images"] == 3
