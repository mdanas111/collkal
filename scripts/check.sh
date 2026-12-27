#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

bash "${SCRIPT_DIR}/build.sh" --release
bash "${SCRIPT_DIR}/test.sh"  
bash "${SCRIPT_DIR}/example.sh"
