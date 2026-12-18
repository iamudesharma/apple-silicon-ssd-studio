#!/bin/zsh
set -eu
cd "${0:A:h:h}"
python3 tools/prepare.py
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build --target llama-server q4-check q4-delta-test q4-parity q4-rollback q4-draft-rollback q4-replay q4-ab q4-dense q4-norm -j "${JOBS:-3}"
