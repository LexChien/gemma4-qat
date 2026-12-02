#!/bin/bash
# M14: board-only venv + Jetson AI Lab torch 2.8.0 cu126 cp310. Never touches ~/.local, ~/venvs/cell_sim.
set -euo pipefail
cd ~/gemma4-qat
export PYTHONNOUSERSITE=1
URL=https://pypi.jetson-ai-lab.io/jp6/cu126/+f/62a/1beee9f2f1470/torch-2.8.0-cp310-cp310-linux_aarch64.whl
SHA=62a1beee9f2f147076a974d2942c90060c12771c94740830327cae705b2595fc
W=wheels/torch-2.8.0-cp310-cp310-linux_aarch64.whl
date
[ -f $W ] || curl -fL --retry 3 -o $W.part "$URL" && { [ -f $W ] || mv $W.part $W; }
echo "$SHA  $W" | sha256sum -c -
[ -d venv ] || /usr/bin/python3 -m venv venv
venv/bin/python -m pip install -U pip==24.3.1 2>&1 | tail -2
nice -n 10 venv/bin/python -m pip install "$W" "numpy<2" safetensors 2>&1 | tail -15
venv/bin/python -m pip freeze
date; echo INSTALL_DONE
