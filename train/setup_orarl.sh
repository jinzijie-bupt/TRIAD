#!/usr/bin/env bash
# Clone OraRL at commit e1ec91f into $ORARL_DIR (default: train/_build/orarl) and apply train/orarl_e1ec91f.patch.
# For the Python environment, follow docs/environment.md in the clone.
set -euo pipefail
HERE="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
DST="${ORARL_DIR:-${HERE}/_build/orarl}"

[[ -e "${DST}" ]] && { echo "ERROR: ${DST} exists; remove it or set ORARL_DIR" >&2; exit 2; }
mkdir -p "$(dirname -- "${DST}")"
git clone https://github.com/HVision-NKU/OraRL "${DST}"
cd "${DST}"
git checkout --quiet e1ec91f
git apply "${HERE}/orarl_e1ec91f.patch"
echo "patched OraRL: ${DST}"
