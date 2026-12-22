#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
BUILD_DIR="${ROOT_DIR}/cpp/build"
mkdir -p "${BUILD_DIR}"

echo "==> Running Collkal C++20 unit tests..."
if command -v cmake >/dev/null 2>&1; then
  cmake -S "${ROOT_DIR}/cpp" -B "${BUILD_DIR}" -DCMAKE_BUILD_TYPE=Release >/dev/null
  cmake --build "${BUILD_DIR}" --target CollkalTests CollkalAdvancedTests CollkalStressTests CollkalExtendedTests collkal_cli
  ctest --test-dir "${BUILD_DIR}" --output-on-failure
else
  CXX="${CXX:-g++}"
  "${CXX}" -std=c++20 -O2 -Wall -Wextra -I"${ROOT_DIR}/cpp/include" \
    "${ROOT_DIR}/cpp/tests/collkal_tests.cpp" -o "${BUILD_DIR}/CollkalTests"
  "${BUILD_DIR}/CollkalTests"
  "${CXX}" -std=c++20 -O2 -Wall -Wextra -I"${ROOT_DIR}/cpp/include" \
    "${ROOT_DIR}/cpp/src/c_api.cpp" "${ROOT_DIR}/cpp/tests/collkal_advanced_tests.cpp" \
    -o "${BUILD_DIR}/CollkalAdvancedTests"
  "${BUILD_DIR}/CollkalAdvancedTests"
  "${CXX}" -std=c++20 -O2 -Wall -Wextra -pthread -I"${ROOT_DIR}/cpp/include" \
    "${ROOT_DIR}/cpp/tests/collkal_stress_tests.cpp" -o "${BUILD_DIR}/CollkalStressTests"
  "${BUILD_DIR}/CollkalStressTests"
  "${CXX}" -std=c++20 -O2 -Wall -Wextra -pthread -I"${ROOT_DIR}/cpp/include" \
    "${ROOT_DIR}/cpp/tests/collkal_extended_tests.cpp" -o "${BUILD_DIR}/CollkalExtendedTests"
  "${BUILD_DIR}/CollkalExtendedTests"
  "${CXX}" -std=c++20 -O2 -Wall -Wextra -I"${ROOT_DIR}/cpp/include" \
    "${ROOT_DIR}/cpp/tools/collkal_cli.cpp" -o "${BUILD_DIR}/collkal_cli"
  "${BUILD_DIR}/collkal_cli" gpu
fi

echo "==> Running Collkal Python 3 unit tests..."
python3 -m unittest discover -s "${ROOT_DIR}/python/tests" -p "test_*.py" -v
