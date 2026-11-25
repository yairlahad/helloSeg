# helloSeg

Multi-class semantic segmentation: PyTorch + segmentation-models-pytorch.
One specialised model per fruit; fruits never mix.

![test images: image, label, prediction](docs/test_examples.jpg)
*Each fruit's model on one of its test images.*

## Setup
```
pip install -r requirements.txt
```

## Data
- Each fruit has its own store `data/<fruit>/` with its own IDs and train/val/test split (`part` in its `sources.csv`). Layout: `seg/store.py`.
- Classes are shared by all fruits: `data/classes.json`.
- Import a raw drop into its fruit's store:
  ```
  python3 -m tools.import_data <folder|zip> --fruit <fruit> --source <name> [--sub <dir>] [--val <recording> ...] [--test <recording> ...]
  ```

## Run
`config.yaml` holds all settings; its `fruit` picks the store.
```
python3 main.py [--steps ...] [-v]     # see -h
```
- Steps run in order: inspect → train → test → predict.
- Each run writes `runs/<fruit>_<run_name>_<time>/`; reproduce it with `-c runs/<fruit>_<run_name>_<time>/config.yaml`. Its files: `seg/runs.py`.
- `--steps predict --input <folder>` saves the model's masks for that folder in its run, under `preds/` (see `seg/predict.py`).

## After training
1. Look at its mistakes on val/test images (`part` in `sources.csv`): `python3 -m learn.batch <id>`.
2. Change one setting in `config.yaml`, retrain, and compare runs by their `train_metrics.csv` and test scores.

## Code
- `main.py`: entry point; its docstring shows the whole pipeline
- `seg/inspect_data.py`: check the data before training (split sizes, class shares)
- `seg/train.py`: train a model, keep the best epoch
- `seg/test.py`: score a model on the test images
- `seg/predict.py`: run a model on new, unlabeled images
- `seg/store.py`: where data lives and what `sources.csv` holds
- `seg/runs.py`: what a run folder holds (weights, metrics, predictions)
- `seg/data.py`: load images and masks, resize, augment
- `seg/model.py`: build the network (encoder → decoder → head)
- `seg/metrics.py`: IoU, the score used everywhere
- `tools/import_data.py`: add a raw drop (folder or zip) to a fruit's store
- `learn/batch.py`: one image, its label and the model's prediction, side by side
