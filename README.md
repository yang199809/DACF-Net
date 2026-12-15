# DACF-Net

MMDetection-style training code for [DACF-Net](https://doi.org/10.1080/17538947.2026.2696657), a SAR ship detection and instance segmentation model. The detector combines Hybrid Task Cascade, MSAGFPN and CAGARPNHead.

## Layout

~~~text
configs/dacf_net/
  ssdd/                     # PSeg-SSDD, one ship class
  hrsid/                    # HRSID, one ship class
mmdet/                      # MMDetection 3.3.0 runtime + DACF-Net modules
tools/                      # standard train.py, test.py, and distributed launchers
requirements/               # dependencies for the tested CUDA stack
~~~

Eight backbone variants are available for each dataset: ResNet-101, ResNet-50, ResNeXt-101, ResNeSt-101, ConvNeXt-Tiny, EdgeNeXt-Small, EdgeNeXt-Base and FasterNet-S. HRSID also has two 1024 input variants. The configurations preserve the settings of the supplied experiment configurations; they are not guarantees that every variant reproduces the paper's reported score.

## Install

Use Linux x86_64, Python 3.10, a CUDA-capable NVIDIA GPU and a driver compatible with the CUDA 11.8 PyTorch wheel. Run from the repository root in a clean environment:

~~~bash
conda create -n dacfnet python=3.10 -y
conda activate dacfnet
bash tools/install_dacf.sh
~~~

The installer uses PyTorch 2.1.0 / torchvision 0.16.0, full MMCV 2.1.0, MMEngine 0.9.0, MMPreTrain 1.1.0, and installs this MMDetection fork in editable mode. **Do not substitute mmcv-lite**: the model uses compiled operators including deformable convolution and masked convolution. Do not install another mmdet in this environment. The Git repository contains no binary weights.

## Prepare datasets

Obtain [PSeg-SSDD (official SSDD release)](https://github.com/TianwenZhang0825/Official-SSDD) or [HRSID (official repository)](https://github.com/chaozhong2010/HRSID) under the provider's terms. Use instance masks, not the box-only SSDD edition. Prepare COCO instance JSON with a single category named **ship** (lowercase). HRSID's COCO annotation filenames can be used as shown below; if the provider layout differs, adapt the paths to the source as needed. For PSeg-SSDD XML or LabelMe data, convert the original ship polygons to COCO polygons or RLE and retain the intended train/test split; do not turn bounding boxes into masks. The repository does not bundle the converted dataset, split lists, or original imagery.

~~~text
data/SSDD/
  annotations/train.json
  annotations/test.json
  images/train/<images>
  images/test/<images>
data/HRSID/
  annotations/train2017.json
  annotations/test2017.json
  images/<images>
~~~

Each image's COCO file_name is relative to its configured image directory. Include images, annotations and categories, with bbox, area, iscrowd, category_id and segmentation for each instance. Keep the class code and annotations consistent. For datasets outside the repo, export DACF_SSDD_ROOT or DACF_HRSID_ROOT as an absolute directory. Inspect resolved files before training:

~~~bash
python tools/check_dacf.py configs/dacf_net/ssdd/dacf_resnet101.py --check-data
~~~

**Validation protocol:** The original configurations use the supplied test annotations for in-training validation. For a new experiment with a held-out test set, set val_dataloader.dataset.ann_file, val_dataloader.dataset.data_prefix.img (if different) and val_evaluator.ann_file to an independent validation split. Leave the test entries unchanged. Do not choose a checkpoint on the held-out test set.

## Train and evaluate

~~~bash
python tools/train.py configs/dacf_net/ssdd/dacf_resnet101.py
python tools/train.py configs/dacf_net/hrsid/dacf_edgenext_base.py
python tools/test.py configs/dacf_net/ssdd/dacf_resnet101.py path/to/trained_checkpoint.pth
~~~

Run one training command at a time on a single GPU. For multiple GPUs use bash tools/dist_train.sh CONFIG NUM_GPUS. Use --work-dir to set a different output folder and --resume to resume a run. Pretrained backbone weights are obtained on demand from the URLs in the configs. For an offline copy, override model.backbone.init_cfg.checkpoint with a local file of the same upstream checkpoint. To train without ImageNet initialization, add --cfg-options model.backbone.init_cfg=None. These are different training protocols. The test command requires a full trained DACF-Net checkpoint, not an ImageNet backbone file.

For a quick build check without datasets or downloads, run:

~~~bash
python tools/check_dacf.py --all
~~~

To test the actual train and test entry points on a tiny generated dataset (CUDA, no downloads; not a benchmark), run:

~~~bash
python tools/smoke_dacf.py configs/dacf_net/ssdd/dacf_resnet101.py
~~~

## Implementation and citation

The DACF-Net-specific files are mmdet/models/necks/msagfpn.py, mmdet/models/dense_heads/caga_rpn_head.py and mmdet/models/dense_heads/context_aware_guided_anchor_head.py. FasterNet support is in mmdet/models/backbones/fasternet.py. See [CITATION.cff](CITATION.cff), [the article](https://doi.org/10.1080/17538947.2026.2696657), and [third-party notices](THIRD_PARTY_NOTICES.md).
