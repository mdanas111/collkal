#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
BUILD_TYPE="Debug"
CXX_OPT="-O0 -g"

if [[ "${1:-}" == "--release" ]]; then
  BUILD_TYPE="Release"
  CXX_OPT="-O3 -DNDEBUG"
fi
 
echo "==> Building Collkal C++20 library & Python bytecode (${BUILD_TYPE})..."

if command -v cmake >/dev/null 2>&1; then
  cmake -S "${ROOT_DIR}/cpp" -B "${ROOT_DIR}/cpp/build" -DCMAKE_BUILD_TYPE="${BUILD_TYPE}"
  cmake --build "${ROOT_DIR}/cpp/build" --target CollkalTests CollkalAdvancedTests CollkalStressTests CollkalExtendedTests collkal_cli
else
  CXX="${CXX:-g++}"
  mkdir -p "${ROOT_DIR}/cpp/build"
  "${CXX}" -std=c++20 ${CXX_OPT} -Wall -Wextra -I"${ROOT_DIR}/cpp/include" \
    -c "${ROOT_DIR}/cpp/src/c_api.cpp" -o "${ROOT_DIR}/cpp/build/c_api.o"
  "${CXX}" -std=c++20 ${CXX_OPT} -Wall -Wextra -I"${ROOT_DIR}/cpp/include" \
    -c "${ROOT_DIR}/cpp/tests/collkal_tests.cpp" -o "${ROOT_DIR}/cpp/build/collkal_tests.o"
  "${CXX}" -std=c++20 ${CXX_OPT} -Wall -Wextra -I"${ROOT_DIR}/cpp/include" \
    -c "${ROOT_DIR}/cpp/tests/collkal_advanced_tests.cpp" -o "${ROOT_DIR}/cpp/build/collkal_advanced_tests.o"
  "${CXX}" -std=c++20 ${CXX_OPT} -Wall -Wextra -pthread -I"${ROOT_DIR}/cpp/include" \
    -c "${ROOT_DIR}/cpp/tests/collkal_stress_tests.cpp" -o "${ROOT_DIR}/cpp/build/collkal_stress_tests.o"
  "${CXX}" -std=c++20 ${CXX_OPT} -Wall -Wextra -pthread -I"${ROOT_DIR}/cpp/include" \
    -c "${ROOT_DIR}/cpp/tests/collkal_extended_tests.cpp" -o "${ROOT_DIR}/cpp/build/collkal_extended_tests.o"
  "${CXX}" -std=c++20 ${CXX_OPT} -Wall -Wextra -I"${ROOT_DIR}/cpp/include" \
    -c "${ROOT_DIR}/cpp/tools/collkal_cli.cpp" -o "${ROOT_DIR}/cpp/build/collkal_cli.o"
fi

python3 -m compileall -q "${ROOT_DIR}/python/collkal"
echo "Collkal C++20 and Python build checks succeeded (${BUILD_TYPE})."
