# ELITPC GNN: vertex and track-end reconstruction from raw U/V/W projections

A graph neural network (NuGraph2-like) for ¹⁶O(γ,α)¹²C and ¹²C(γ,α)⁸Be events in the ELITPC. Hits on the U/V/W strips
are combined into 3D spacepoint candidates. The network then:
- classifies each hit and spacepoint;
- rejects ghost spacepoints;
- lets every spacepoint vote for the vertex and for the end of its own track.

`README.md` is the full study log; this file is the map.

## Where to look first

| what | file |
|---|---|
| results, step by step (MC samples, training runs, comparison with TPCReco, data checks) | `README.md` (sections 7–10) |
| original proposal / design | `PROPOSAL.md` |
| error analysis and the improved estimator ("plan A", now the default) | `error_analysis/REPORT.md` |
| model + training code, explained, with a short demo training | `notebooks/GNN_model_and_training.ipynb` |
| load a trained model, predict on a dataset, resolution / efficiency plots as in the ML notebooks | `notebooks/GNN_predict_resolution.ipynb` |
| TPCReco-style event displays with GNN / TPCReco / truth points (incl. 3-α events) | `notebooks/GNN_event_display.ipynb`, PNGs in `notebooks/output/event_display/` |
| comparison notebooks in the format of `ELITPC_analysis_ML.ipynb` | `ELITPC_analysis_GNN_v1_geant.ipynb`, `..._v1_toy.ipynb` (conclusions in `nb_analysis/`) |

## Code (`scripts/`)

| file | role |
|---|---|
| `gnn_model.py` | model (`Net`), features, losses, inference `predict`, estimators (`estimate_A`, `be_ends`) |
| `train_gnn.py` | full training script (used for the runs below, on an L40S GPU) |
| `gnn_datasets.py` | dataset presets (MC / data / CNN reference sample), truth and TPCReco matching, raw images |
| `build_graphs.py`, `sp_tools.py`, `build_infer.py` | raw image → hits → spacepoints → graph |
| `make_labels.py` | per-hit MC truth labels (TrackCharge) |
| `event_display_tpc.py` | the display |
| `gen_mc_*.sh`, `pipeline_*.sh` | MC production (TPCReco MC chain, see `patches/`) |
| `build_gnn_notebooks.py`, `run_nb.py` | build / execute the notebooks |
| `export_repo.sh` | produced this repo from the working area |

## Trained models (`runs/<name>/best.pt`, state dict for `gnn_model.Net(hidden, iters)`; settings in `args.json`)

| run | trained on |
|---|---|
| `v1_geant` | Geant4 MC, 130 mbar, tuned electronics (**default**) |
| `v1_toy` | toy-ionisation MC, 130 mbar |
| `g190` | Geant4 MC, 190 mbar, conditions of the CNN reference sample |
| `v0_mirror` | first version (older MC) |

```python
import sys; sys.path.insert(0, "scripts")
import gnn_model as gm
model, args = gm.load_model("v1_geant", "best", "cuda:0")
P = gm.predict(model, graphs)      # graphs: list of dicts from build_graphs / build_infer
```

## Not included (too large)

- MC images, labels and graphs (~230 GB). They are regenerated with `scripts/gen_mc_*.sh` and `pipeline_*.sh`.
- Raw data.
- Prediction pickles.

The scripts use absolute paths of the original server (`/home/jovyan/TPCReco/claude_results/...`). Adjust `B` / `CR` at
the top of `gnn_datasets.py`, `gnn_model.py` and the scripts to run elsewhere.

Other directories:
- `external/`: the strip geometry files that `gnn_datasets.py` reads from `deco_usecases/`.
- `patches/`: the TPCReco MC changes used to make the samples, as a `git diff` of a recent TPCReco checkout: a
  uniform energy provider, optional straggling in the toy simulator, and exporter / run-controller changes.
  Described in `CHANGES_claude.md`.
- `mc_configs/`: the configs of the MC samples.
