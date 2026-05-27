# Dog Breed Identification experiments

Contest: https://www.kaggle.com/c/dog-breed-identification

## Current result

| Experiment | Model | Kaggle log loss |
|---|---|---:|
| Baseline | ResNet18 | 1.16738 |

Lower log loss is better. Uniform predictions for 120 classes give approximately `4.79`.

## What the script supports

`baseline_resnet.py` trains a pretrained image model, evaluates it on the same
stratified validation split, saves the best checkpoint, and creates a Kaggle
submission.

Available experiment options:

- models: `resnet18`, `mobilenet_v3_large`, `resnet50`;
- augmentations: `none`, `basic`, `strong`;
- regularization: `--dropout`, `--label-smoothing`;
- optimization: `--scheduler`, `--grad-clip`;
- inference improvement: `--tta-hflip`.

`strong` augmentation applies crop/zoom, horizontal mirror, rotation,
brightness/contrast changes and `RandomErasing` (cutout-like masking). Vertical
flip is intentionally excluded because upside-down dogs do not match normal
competition images.

## Experiment order

Run each experiment with a separate checkpoint, history and submission file.
Compare `valid_loss` in each history CSV before uploading the strongest
submission to Kaggle.

When the script is run inside a Kaggle notebook, append this argument to every
command:

```powershell
--data-dir /kaggle/input/dog-breed-identification
```

New pretrained architectures may need Kaggle Internet enabled once to download
their ImageNet weights.

### 0. Original-style baseline

```powershell
python baseline_resnet.py --model resnet18 --epochs 3 --batch-size 32 --checkpoint resnet18_basic.pt --history history_resnet18_basic.csv --submission submission_resnet18_basic.csv
```

### 1. Same model with improved training

```powershell
python baseline_resnet.py --model resnet18 --augmentation strong --epochs 8 --batch-size 32 --lr 0.0001 --dropout 0.3 --scheduler --grad-clip 1.0 --checkpoint resnet18_strong.pt --history history_resnet18_strong.csv --submission submission_resnet18_strong.csv --tta-hflip
```

This experiment isolates the effect of augmentations and training settings while
keeping the original ResNet18 architecture.

### 2. MobileNetV3 Large

MobileNet is a lightweight architecture. It checks whether a more efficient
model can improve predictions without substantially increasing complexity.

```powershell
python baseline_resnet.py --model mobilenet_v3_large --augmentation strong --epochs 10 --batch-size 32 --lr 0.0001 --dropout 0.3 --scheduler --grad-clip 1.0 --label-smoothing 0.05 --checkpoint mobilenet_strong.pt --history history_mobilenet_strong.csv --submission submission_mobilenet_strong.csv --tta-hflip
```

### 3. ResNet50

ResNet50 is a deeper model from the same residual-network family as the
baseline. This experiment tests whether additional model capacity helps with
fine-grained differences between visually similar dog breeds.

```powershell
python baseline_resnet.py --model resnet50 --augmentation strong --epochs 10 --batch-size 16 --lr 0.00005 --dropout 0.3 --scheduler --grad-clip 1.0 --label-smoothing 0.05 --checkpoint resnet50_strong.pt --history history_resnet50_strong.csv --submission submission_resnet50_strong.csv --tta-hflip
```

## Recreate a submission from saved weights

Use exactly the same model and dropout settings that were used while training:

```powershell
python baseline_resnet.py --model mobilenet_v3_large --dropout 0.3 --checkpoint mobilenet_strong.pt --submission submission_mobilenet_strong.csv --predict-only --tta-hflip
```

## Results table to fill after runs

| Experiment | Model | Augmentation | Best validation log loss | Kaggle log loss |
|---|---|---|---:|---:|
| Baseline | ResNet18 | basic | - | 1.16738 |
| ResNet18 strong | ResNet18 | strong |  |  |
| MobileNet strong | MobileNetV3 Large | strong |  |  |
| ResNet50 strong | ResNet50 | strong |  |  |
