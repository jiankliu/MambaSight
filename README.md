# MambaSight

**MambaSight: Neural Activity Decoding and Video Reconstruction Based on Selective State Space Models**

MambaSight reconstructs a grayscale movie frame from neural spike sequences recorded while mice viewed natural movies. Each input window spans eight consecutive frames. The model reconstructs the seventh frame.

This repository provides the [PyTorch model](model.py) shown in Figure 1 and a [sample preparation script](make_data.py) for **Natural Movie One** from the Allen Brain Observatory Visual Coding Neuropixels dataset.

## Model architecture

![Figure 1. Selective state space block, temporal information extraction and integration, and spatial image reconstruction.](Figure.svg)

**Temporal information extraction and integration.** For each spike sequence, the model learns to combine the current temporal position with the four positions on either side. Two fully connected layers map the 100 inputs at each position to 256 features. Four selective state space blocks and two groups of temporal convolutions integrate these features over time. Four aggregation heads compute weighted sums over the sequence. The model concatenates the four vectors and projects them into a single 256-dimensional vector.

**Spatial image reconstruction.** A linear projection produces 96 feature maps of size 10 × 19. Three upsampling and convolution stages increase the spatial dimensions to 80 × 152. The decoder resizes the feature maps to 76 × 152, refines them using convolutions and three residual blocks, and produces a grayscale image through a final convolution and sigmoid activation.

## Quick start

Use Python 3.10 or later and run the following command from the repository root.

```bash
python -m pip install -r requirements.txt
```

This example checks the input and output shapes with randomly initialized weights. Trained weights are not included.

```python
import torch
from model import Model

model = Model().eval()
spikes = torch.rand(1, 256, 100)

with torch.inference_mode():
    prediction = model(spikes)

print(prediction.shape)  # torch.Size([1, 1, 76, 152])
```

## Data

Each sample combines five recordings with 20 spike sequences per recording. The eight-frame window contains 256 temporal positions. Each output file pairs a `spikes` array of shape `[256, 100]` with a grayscale `target` array of shape `[1, 76, 152]`.

The script reads preprocessed spike arrays and movie frames. Replace `<stimulus>` with the directory name defined by `MOVIE` in `make_data.py`.

```text
Allen_dataset/
├── signal/<stimulus>/<session>/<frame>/<presentation>.npz
└── image/<stimulus>/<frame>.png
```

Each signal file must contain an `arr_0` array with 20 rows and at least 32 columns. The script takes the first 32 temporal positions per frame. Replace the example root with your data directory and choose a new output directory.

```bash
python make_data.py --root /path/to/Allen_dataset --out prepared_data --limit 10
```

Omit `--limit` to export all complete samples. The script creates paired samples only. Dataset partitioning and training are outside the scope of this release.
