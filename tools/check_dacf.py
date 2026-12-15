"""Build DACF-Net or verify the COCO input paths without starting training."""
import argparse
import gc
import json
from pathlib import Path

from mmengine.config import Config

from mmdet.registry import MODELS
from mmdet.utils import register_all_modules


def check_data(cfg):
    for split in ('train', 'val', 'test'):
        ds = cfg[split + '_dataloader']['dataset']
        root = Path(ds.data_root)
        ann_path = root / ds.ann_file
        with ann_path.open(encoding='utf8') as src:
            ann = json.load(src)
        images, instances, categories = (ann[key] for key in ('images', 'annotations', 'categories'))
        if set(c['name'] for c in categories) != set(ds.metainfo.classes):
            raise ValueError(f'{split}: COCO category names do not match {ds.metainfo.classes}')
        if not images or not instances or any(
            not obj.get('segmentation') or not {'bbox', 'category_id', 'area', 'iscrowd'} <= obj.keys()
            for obj in instances
        ):
            raise ValueError(f'{split}: empty dataset or missing COCO instance mask fields')
        ids = {img['id'] for img in images}
        cat_ids = {cat['id'] for cat in categories}
        if len(ids) != len(images) or any(
            x['image_id'] not in ids or x['category_id'] not in cat_ids for x in instances
        ):
            raise ValueError(f'{split}: duplicate image IDs or invalid annotation references')
        image_root = root / ds.data_prefix.img
        missing = [img['file_name'] for img in images if not (image_root / img['file_name']).is_file()]
        if missing:
            raise FileNotFoundError(f'{split}: {len(missing)} missing image(s), e.g. {missing[:3]}')
        print(f'{split}: {len(images)} images, {len(instances)} annotations')
        if split != 'train':
            evaluator = cfg[split + '_evaluator']
            if Path(evaluator.ann_file).resolve() != ann_path.resolve():
                raise ValueError(f'{split}: evaluator annotation file differs from the dataset')


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('config', nargs='?')
    p.add_argument('--all', action='store_true')
    p.add_argument('--check-data', action='store_true')
    a = p.parse_args()
    if a.all == bool(a.config) or (a.all and a.check_data):
        p.error('Specify one config (optionally --check-data) or --all.')
    project = Path(__file__).resolve().parents[1]
    paths = sorted((project / 'configs/dacf_net').glob('*/*.py')) if a.all else [Path(a.config)]
    register_all_modules(init_default_scope=True)
    for path in paths:
        cfg = Config.fromfile(path)
        if a.check_data:
            check_data(cfg)
            continue
        cfg.model.backbone.init_cfg = None
        model = MODELS.build(cfg.model)
        assert type(model.neck).__name__ == 'MSAGFPN'
        assert type(model.rpn_head).__name__ == 'CAGARPNHead'
        print(f'{path}: {type(model.backbone).__name__}, {sum(p.numel() for p in model.parameters()):,} params')
        del model
        gc.collect()


if __name__ == '__main__':
    main()
