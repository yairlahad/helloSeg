# helloSeg

Multi-class semantic segmentation: PyTorch + segmentation-models-pytorch.

## Flow
`main.py` loads `config.yaml` and runs the chosen steps in order: inspect → train → test → predict.

## Setup
`pip install -r requirements.txt`

## Data
Raw drops are imported into one store (layout in `seg/store.py`):
```
python3 -m tools.import_data <folder|zip> --root data --source <name> [--sub <dir>] [--test <recording> ...]
```
Train/val are chosen per run in `config.yaml` (`data.split`, recordings from `data/sources.csv`). Test is `data/test/`, which training never reads.

## Run
`python3 main.py [--steps ...] [-v]`. See `python3 main.py -h`. Each run writes `runs/<run_name>_<time>/`; reproduce it with `-c runs/<run_name>_<time>/config.yaml`.

## Code
- `main.py`: CLI, pipeline overview
- `seg/inspect_data.py`, `train.py`, `test.py`, `predict.py`: one step each, `run(cfg, ...)`
- `seg/store.py`: data store schema; `tools/import_data.py`: raw drop → store
- `seg/data.py`: splits, transforms, loaders
- `seg/model.py`, `seg/metrics.py`: model builder, IoU
