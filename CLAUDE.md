# CLAUDE.md

Read README.md and main.py's docstring first.

## Rules
- Keep it simple: plain PyTorch + smp, no Lightning/Hydra/extra frameworks or abstraction layers.
- `main.py` is the only training CLI. Steps live in `seg/<step>.py` as `run(cfg, ...)`, with no argparse. Data import (`tools/import_data.py`) is separate.
- All settings go in `config.yaml`, not in CLI flags or constants.
- Data store layout, files and fields are defined only in `seg/store.py`; never repeat them elsewhere.
- Preprocessing happens on the fly in `seg/data.py`; training writes nothing but `runs/`.
- README stays minimal; explanations go in docstrings next to the code.
- No comments that restate the code; comment only on intent or a non-obvious detail.
- Console extras go through `seg/timing.py` (`log`, `timed`), shown only with `-v`.
- Run with `python3`.

## Open
- `date` / `drone` in `sources.csv` are empty; fill them by hand or extend the import.
- Cables data (0/255 binary masks, flat folders) is not imported yet.
