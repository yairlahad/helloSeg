# helloSeg

Multi-class semantic segmentation: PyTorch + segmentation-models-pytorch.

## Flow
One specialised model per fruit; fruits never mix. `main.py` loads `config.yaml`, whose `fruit` picks the domain, and runs the chosen steps in order: inspect → train → test → predict.

## Setup
`pip install -r requirements.txt`

## Data
Each fruit has its own store, `data/<fruit>/` (layout in `seg/store.py`), with its own IDs and train/val/test split (`part` in its `sources.csv`). Classes are shared: `data/classes.json`. Raw drops are imported into their fruit's store:
```
python3 -m tools.import_data <folder|zip> --fruit <fruit> --source <name> [--sub <dir>] [--val <recording> ...] [--test <recording> ...]
```

## Run
`python3 main.py [--steps ...] [-v]`. See `python3 main.py -h`. Each run writes `runs/<fruit>_<run_name>_<time>/`; reproduce it with `-c runs/<fruit>_<run_name>_<time>/config.yaml`.

## Code
- `main.py`: CLI, pipeline overview
- `seg/inspect_data.py`, `train.py`, `test.py`, `predict.py`: one step each, `run(cfg, ...)`
- `seg/store.py`: data store schema; `tools/import_data.py`: raw drop → store
- `seg/data.py`: splits, transforms, loaders
- `seg/model.py`, `seg/metrics.py`: model builder and forward pass, IoU
- `learn/batch.py`: one image, its mask and a trained model's prediction (`python3 -m learn.batch <id>`)
