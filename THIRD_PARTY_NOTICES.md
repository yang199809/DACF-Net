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
  The adapted file retains that notice; see [the MIT terms below](#fasternet-mit-license). Its linked
  checkpoint is not redistributed here.
- External datasets and checkpoints are governed by their respective providers.
  This repository includes neither. The article's publishing terms do not set the
  terms for these external assets.

## FasterNet MIT License

MIT License

Copyright (c) Microsoft Corporation.

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in
all copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN
THE SOFTWARE.
