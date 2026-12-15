#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."
python -c 'import sys; assert sys.version_info[:2] == (3, 10), "Use Python 3.10 for this pinned environment"'
python -m pip install 'setuptools<70' wheel
python -m pip install torch==2.1.0 torchvision==0.16.0 --index-url https://download.pytorch.org/whl/cu118
python -m pip install --only-binary=:all: --no-deps mmcv==2.1.0 -f https://download.openmmlab.com/mmcv/dist/cu118/torch2.1/index.html
python -m pip install -r requirements/dacf.txt
python -m pip install -e . --no-deps --no-build-isolation
python -c 'import torch, mmcv, mmdet, mmpretrain; from mmcv.ops import DeformConv2d, MaskedConv2d; print(torch.__version__, mmcv.__version__, mmdet.__file__, mmpretrain.__version__, "CUDA available:", torch.cuda.is_available())'
