"""Run real MMDetection train.py and test.py on synthetic COCO masks."""
import argparse
import json
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import torch
from mmengine.config import Config
from PIL import Image


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('config')
    a = parser.parse_args()
    if not torch.cuda.is_available():
        parser.error('A CUDA GPU and full MMCV are required for this smoke test.')
    root = Path(__file__).resolve().parents[1]
    cfg = Config.fromfile(a.config)
    with tempfile.TemporaryDirectory(prefix='dacf-smoke-') as td:
        tmp = Path(td)
        img_root = tmp / 'images'
        img_root.mkdir()
        rng = np.random.default_rng(17)
        images, annotations = [], []
        for i in range(1, 3):
            rgb = rng.integers(24, 62, size=(128, 128, 3), dtype=np.uint8)
            rgb[44:84, 39:89] = 220
            name = f'{i}.png'
            Image.fromarray(rgb).save(img_root / name)
            images.append(dict(id=i, file_name=name, width=128, height=128))
            annotations.append(dict(
                id=i, image_id=i, category_id=1, bbox=[39, 44, 50, 40],
                area=2000, iscrowd=0,
                segmentation=[[39, 44, 89, 44, 89, 84, 39, 84]]))
        ann = tmp / 'instances.json'
        ann.write_text(json.dumps(dict(
            info={}, licenses=[], images=images, annotations=annotations,
            categories=[dict(id=1, name='ship', supercategory='ship')])))
        for split in ('train', 'val', 'test'):
            dl = cfg[split + '_dataloader']
            dl.batch_size = 2 if split == 'train' else 1
            dl.num_workers = 0
            dl.persistent_workers = False
            ds = dl.dataset
            ds.data_root = str(tmp)
            ds.ann_file = ann.name
            ds.data_prefix.img = 'images/'
            for transform in ds.pipeline:
                if transform.type == 'Resize':
                    transform.scale = (128, 128)
            if split != 'train':
                cfg[split + '_evaluator'].ann_file = str(ann)
        cfg.model.backbone.init_cfg = None
        cfg.train_cfg.max_epochs = 1
        cfg.train_cfg.val_interval = 1
        cfg.param_scheduler = []
        cfg.default_hooks.logger.interval = 1
        cfg.default_hooks.checkpoint.interval = 1
        cfg.default_hooks.checkpoint.save_optimizer = False
        cfg.default_hooks.checkpoint.save_param_scheduler = False
        cfg.randomness = dict(seed=17)
        cfg.work_dir = str(tmp / 'work')
        config = tmp / 'smoke.py'
        cfg.dump(str(config))
        subprocess.run([sys.executable, str(root / 'tools/train.py'), str(config)],
                       cwd=root, check=True)
        checkpoint = Path(cfg.work_dir) / 'epoch_1.pth'
        if not checkpoint.is_file():
            raise FileNotFoundError(checkpoint)
        subprocess.run([sys.executable, str(root / 'tools/test.py'), str(config),
                        str(checkpoint), '--work-dir', str(tmp / 'test')],
                       cwd=root, check=True)
        print('PASS: training step, checkpoint save, and test completed.')


if __name__ == '__main__':
    main()
