#!/usr/bin/env bash
# Build ABC (Berkeley logic synthesis) at a pinned commit into third_party/abc/.
# Usage: scripts/setup/build_abc.sh [-j JOBS]
# Needs: git, make, gcc/g++ (on PACE: `module load gcc` if the default is too old).
set -euo pipefail
ABC_COMMIT="${ABC_COMMIT:-ba65576141a5a0f605d2876ad5041e3ec7dfbf59}"
JOBS="${JOBS:-$(nproc)}"
ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
DEST="$ROOT/third_party/abc"
SRC="${ABC_SRC:-$ROOT/third_party/abc-src}"

if [[ -x "$DEST/abc" ]]; then
  echo "[abc] already built: $DEST/abc (delete it to rebuild)"; exit 0
fi
if [[ ! -d "$SRC/.git" ]]; then
  git clone https://github.com/berkeley-abc/abc.git "$SRC"
fi
git -C "$SRC" fetch -q origin "$ABC_COMMIT" 2>/dev/null || true
git -C "$SRC" checkout -q "$ABC_COMMIT"
# No readline: avoids a system dependency and is irrelevant for scripted use.
make -C "$SRC" -j"$JOBS" ABC_USE_NO_READLINE=1 ABC_USE_PIC=1 abc
mkdir -p "$DEST"
cp "$SRC/abc" "$DEST/abc"
cp "$SRC/abc.rc" "$DEST/abc.rc"
echo "$ABC_COMMIT" > "$DEST/COMMIT"
"$DEST/abc" -q "version" || true
echo "[abc] built $DEST/abc at $ABC_COMMIT"
