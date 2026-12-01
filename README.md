# Lab - Setup a project from scratch

PyTorch project structure for Tiny ImageNet-200 classification using `CustomNet` and Weights & Biases experiment tracking.

## Project Structure

- `checkpoints/` — Saved model weights (`best_model.pth`) and generated plots (ignored by Git)
- `data/dataloader_lab2.py` — Dataset preparation and `train`/`val` DataLoaders
- `dataset/` — Local dataset storage (`tiny-imagenet-200`, ignored by Git)
- `models/customnet_lab2.py` — `CustomNet` CNN architecture
- `utils/download_dataset.py` — Script to download and extract Tiny ImageNet-200
- `utils/visualize.py` — Sample image grid and training curve plotting utilities
- `train.py` — Training loop, W&B logging, checkpointing, and plot generation
- `eval.py` — Validation loop and standalone checkpoint evaluation

## Quickstart

```bash
pip install -r requirements.txt
python utils/download_dataset.py
python train.py
python eval.py
python -m utils.visualize --save-path checkpoints/sample_images.png
```
