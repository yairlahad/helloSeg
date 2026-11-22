# CLAUDE.md

Read README.md and main.py's docstring first.

## Rules
- Keep it simple: plain PyTorch + smp, no Lightning/Hydra/extra frameworks or abstraction layers.
- `main.py` is the only training CLI. Steps live in `seg/<step>.py` as `run(cfg, ...)`, with no argparse. Data import (`tools/import_data.py`) is separate.
- All settings go in `config.yaml`, not in CLI flags or constants.
- The domain is a variable (`fruit` in the config), never a constant: no fruit names in code, docs, or file names; only the store folders `data/<fruit>/` are named after it. One model per fruit; never mix them in a run.
- Data store layout, files and fields are defined only in `seg/store.py`; never repeat them elsewhere.
- Preprocessing happens on the fly in `seg/data.py`; training writes nothing but `runs/`.
- README stays minimal; explanations go in docstrings next to the code.
- No comments that restate the code; comment only on intent or a non-obvious detail.
- Console extras go through `seg/timing.py` (`log`, `timed`), shown only with `-v`.
- Run with `python3`.

## Open
- `date` / `drone` in `sources.csv` are empty; fill them by hand or extend the import.
- Cables data (0/255 binary masks, flat folders) is not imported yet.
- When the stores were split per fruit, the second fruit's IDs were renumbered from 1, and its val/test recordings were chosen by Claude (see its `sources.csv`); review them.
- Label errors: `data/oranges` val frame 905 has no fruit labelled (neighbours ~3%); check the other frames for the same problem.
- Full training (50 epochs), compared with the 2-epoch smoke run on the same images via `learn.batch`.

## Learning (the user's goal is to understand segmentation, not just run it)
- Outside code: read what segmentation builds on (CNNs, convolution, pooling) and what the encoder / decoder / head split means (U-Net paper, skip connections).
- Write a small U-Net by hand and print the shapes at each layer.
- Train with `weights: null` vs `imagenet` to see what pretraining gives.
