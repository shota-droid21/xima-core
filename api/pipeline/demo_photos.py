"""デモ用の写真（車 42 枚）の読み込み。

写真は**この Apache-2.0 リポジトリには含まれない**。`scripts/fetch-demo-photos.sh` が
Releases から取得して `demo-photos/` に置く（出典と利用条件は同じ場所の LICENSE.txt）。
無い・欠けている・壊れているときは使わず、呼び出し側が図形のデモ（`demo_images.py`）へ
切り替える。写真が無いことを理由にデモを失敗させない。

写真は使い道のラベルごとのフォルダに分けない。分けると答えが見えてしまい、
「似ていても使い道が違う 1 枚を外す」体験にならないため。
"""

from __future__ import annotations

import hashlib
import json
import os
import shutil
from pathlib import Path
from typing import List

# 紹介ページと同じ 3 ラベル。
DEMO_PHOTO_CLASSES: List[str] = ["主画像向け", "細部紹介向け", "今回使わない"]

_CORE_ROOT = Path(__file__).resolve().parents[2]


def demo_photos_dir() -> Path:
    """写真の置き場所。`XIMA_DEMO_PHOTOS_DIR` で変えられる。"""
    override = os.environ.get("XIMA_DEMO_PHOTOS_DIR", "").strip()
    return Path(override) if override else _CORE_ROOT / "demo-photos"


def find_demo_photos(root: Path) -> List[Path]:
    """一覧（manifest.json）どおりに揃った写真を返す。1 枚でも合わなければ空を返す。

    一部だけでデモを作ると、枚数もグループの分かれ方も案内と食い違う。
    """
    try:
        entries = json.loads((root / "manifest.json").read_text(encoding="utf-8"))
        photos: List[Path] = []
        for entry in entries:
            name = entry["filename"]
            if Path(name).name != name:
                return []
            path = root / "images" / name
            if hashlib.sha256(path.read_bytes()).hexdigest() != entry["sha256"]:
                return []
            photos.append(path)
        return photos
    except (OSError, ValueError, KeyError, TypeError):
        return []


def copy_demo_photos(photos: List[Path], source_root: Path) -> int:
    """写真を workspace の source_images 直下へ複製し、枚数を返す。"""
    source_root.mkdir(parents=True, exist_ok=True)
    for path in photos:
        shutil.copyfile(path, source_root / path.name)
    return len(photos)


def build_photo_label_schema() -> dict:
    """車の写真を、紹介ページでの使い道で分ける label schema。"""
    return {
        "version": 2,
        "schema_id": "demo_photo_usage_v1",
        "heads": [
            {
                "id": "split",
                "label": "データ用途",
                "type": "split",
                "choices": ["train", "val", "unassigned"],
            },
            {
                "id": "usage",
                "label": "掲載用途",
                "type": "multi_class",
                "classes": list(DEMO_PHOTO_CLASSES),
            },
        ],
    }
