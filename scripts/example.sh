#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
BUILD_DIR="${ROOT_DIR}/cpp/build"
mkdir -p "${BUILD_DIR}"

echo "==> Running Collkal C++20 QuickStart example..."
if command -v cmake >/dev/null 2>&1; then
  cmake -S "${ROOT_DIR}/cpp" -B "${BUILD_DIR}" -DCMAKE_BUILD_TYPE=Release >/dev/null
  cmake --build "${BUILD_DIR}" --target CollkalExample
  "${BUILD_DIR}/CollkalExample"
else
  CXX="${CXX:-g++}"
  "${CXX}" -std=c++20 -O2 -Wall -Wextra -I"${ROOT_DIR}/cpp/include" \
    "${ROOT_DIR}/cpp/examples/quickstart.cpp" -o "${BUILD_DIR}/CollkalExample"
  "${BUILD_DIR}/CollkalExample"
fi

echo ""
echo "==> Running Collkal Python 3 QuickStart example..."
python3 "${ROOT_DIR}/python/examples/quickstart.py"
