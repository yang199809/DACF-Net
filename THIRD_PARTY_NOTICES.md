# Third-party notices

- **MMDetection**: the base runtime and training/testing entry points are from
  [OpenMMLab MMDetection v3.3.0](https://github.com/open-mmlab/mmdetection/tree/v3.3.0),
  commit 44ebd17b145c2372c4b700bfb9cb20dbd28ab64a, Apache-2.0. The upstream
  license is preserved in LICENSE. Local changes to upstream files register the
  DACF-Net neck/RPN and FasterNet; related custom implementation files are listed
  in the README. Preserve copyright headers.
- **MMPreTrain** is installed separately (v1.1.0) for EdgeNeXt, ConvNeXt and
  ResNeXt. Backbone checkpoint URLs point upstream.
- **FasterNet**: see the [upstream FasterNet repository](https://github.com/JierunChen/FasterNet)
  and the MIT header of its [backbone implementation](https://github.com/JierunChen/FasterNet/blob/master/models/fasternet.py).
  The adapted file retains that notice; see [the MIT terms](licenses/FasterNet-MIT.txt). Its linked
  checkpoint is not redistributed here.
- External datasets and checkpoints are governed by their respective providers.
  This repository includes neither. The article's publishing terms do not set the
  terms for these external assets.
