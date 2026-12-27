#!/usr/bin/env bash
#
# デモ用の写真（車 42 枚・約 5.5 MB）を取得して demo-photos/ に置く。
#
#   ./scripts/fetch-demo-photos.sh
#
# setup.sh から呼ばれる。写真が無くても xima は動く（「デモを作成」は図形になる）ため、
# 失敗は終了コード 1 で伝えるだけにし、セットアップを止めるかは呼び出し側が決める。
#
# 写真は Unsplash のもので、このリポジトリの Apache-2.0 の対象ではない。出典と利用条件は
# 展開先の LICENSE.txt にある。
#
# releases/latest ではなく版を固定する。写真は UI の版とは無関係に変わらず、どの写真かで
# グループの分かれ方が変わるため。差し替えるときは版と SHA-256 を一緒に更新する。
#
set -euo pipefail

CORE_ROOT="$(cd "$(dirname "$0")/.." && pwd)"
DEST="${XIMA_DEMO_PHOTOS_DIR:-$CORE_ROOT/demo-photos}"
RELEASE_REPO="${XIMA_RELEASE_REPO:-shota-droid21/xima-core}"

PHOTOS_VERSION="v1"
PHOTOS_SHA256="27c3d885dd9cb370e5906c6a5d0cfdcdebefa89bbed0d1865e98ba3141d711cf"
URL="${XIMA_DEMO_PHOTOS_URL:-https://github.com/${RELEASE_REPO}/releases/download/demo-photos-${PHOTOS_VERSION}/xima-demo-photos-${PHOTOS_VERSION}.tar}"

PY="$CORE_ROOT/.venv/bin/python"
[ -x "$PY" ] || PY="${XIMA_PYTHON:-python3}"

info() { echo "  $*"; }

MARKER="$DEST/.archive-sha256"
if [ -f "$MARKER" ] && [ "$(cat "$MARKER")" = "$PHOTOS_SHA256" ]; then
  info "デモ用の写真は取得済みです: $DEST"
  exit 0
fi

# 既定以外の場所を指定されたとき、この取得処理が作ったのではないフォルダを消さない。
if [ -e "$DEST" ] && [ ! -f "$MARKER" ] && [ -n "$(ls -A "$DEST" 2>/dev/null)" ]; then
  info "デモ用の写真の置き場所に別のファイルがあるため、取得しません: $DEST"
  exit 1
fi

tmp="$(mktemp -d)"
trap 'rm -rf "$tmp"' EXIT

info "取得中: $URL"
if ! curl -fsSL --connect-timeout 10 --max-time 300 "$URL" -o "$tmp/photos.tar"; then
  info "デモ用の写真を取得できませんでした"
  exit 1
fi

actual="$("$PY" -c 'import hashlib, sys; print(hashlib.sha256(open(sys.argv[1], "rb").read()).hexdigest())' "$tmp/photos.tar")"
if [ "$actual" != "$PHOTOS_SHA256" ]; then
  info "デモ用の写真の内容が想定と違うため、使いません"
  exit 1
fi

# 途中で止まっても半端な状態を残さないよう、展開し終えてから置き換える。
mkdir "$tmp/out"
tar -xf "$tmp/photos.tar" -C "$tmp/out" --strip-components=1
echo "$PHOTOS_SHA256" > "$tmp/out/.archive-sha256"
mkdir -p "$(dirname "$DEST")"
rm -rf "$DEST"
mv "$tmp/out" "$DEST"
info "デモ用の写真を配置: ${DEST}（出典と利用条件: LICENSE.txt）"
