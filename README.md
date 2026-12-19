# A graph neural network for event reconstruction in the ELITPC

A GNN that reconstructs the vertex and the track ends of photo-disintegration events in the ELITPC (the time
projection chamber with U/V/W strip readout used with the TPCReco software) directly from the raw charge
projections. It covers two reactions:

- **¹⁶O(γ,α)¹²C**: two prongs, an α and a short ¹²C;
- **¹²C(γ,α)⁸Be → 3α**: three α.

The network does several things in one pass:
- removes noise hits;
- labels every hit as α, ¹²C or α from ⁸Be;
- rejects "ghost" 3D points;
- lets every real 3D point vote for the vertex and for the end of its own track.

The votes are then turned into the event's vertex and track ends.

<p align="center"><img src="docs/img/evd_data_16O.png" width="100%"><br>
<em>Real data (HIγS 2022, 130 mbar CO₂, Eγ = 9.85 MeV), an ¹⁶O(γ,α)¹²C candidate: raw U/V/W projections (strip vs
time cell) with the GNN result (magenta) and the TPCReco fit (black).</em></p>

<p align="center"><img src="docs/img/evd_data_8Be.png" width="100%"><br>
<em>A ¹²C(γ,α)⁸Be → 3α candidate. The GNN finds the primary α and both ⁸Be α (diamonds). The TPCReco file holds
only the 2-prong α + ¹²C fit.</em></p>

## Idea source: NuGraph2

The design follows **NuGraph2**:

V. Hewes, A. Aurisano, G. Cerati et al., *Graph Neural Network for Neutrino Physics Event Reconstruction*,
Phys. Rev. D 110, 032008 (2024), [arXiv:2403.11872](https://arxiv.org/pdf/2403.11872).

NuGraph2 was built for the wire planes of the MicroBooNE LArTPC. Its ideas, as used here:
- each readout plane is a planar graph of hits with Delaunay edges;
- a set of 3D "nexus" nodes (spacepoints) connects the planes;
- message passing alternates between in-plane updates and plane ↔ 3D updates.

That fits the ELITPC well: three strip planes at 120° share one time axis, so a 3D point is a U/V/W hit triplet in
the same time bin.

**Differences from NuGraph2:**

| | NuGraph2 | this GNN |
|---|---|---|
| detector / task | MicroBooNE wires; per-hit filter and semantic labels | ELITPC strips; labels **and** vertex / track-end regression |
| 3D nodes | featureless "virtual" nexus nodes | spacepoints with features: position, charge on each plane, charge-solve weight, triplet residual |
| messages | attention-weighted | gated edge MLPs (message × sigmoid gate, mean aggregation, residual update) |
| 3D-node outputs | none | real/ghost score, class, and 3D offsets to the vertex and to its own track end |
| event output | none | vertex, α end, ¹²C end (or the two ⁸Be-α ends) from the spacepoint votes |

## From raw data to a graph

The input is the raw event image of 3 planes × 256 strips × 512 time cells (25 MHz, 40 ns per cell). The
preprocessing is in `scripts/sp_tools.py` and `scripts/build_graphs.py`.

1. **Hits.**
   - Subtract the common mode.
   - Deconvolve the AGET electronics response (232 ns shaping) to an 80 ns Gaussian.
   - Apply a per-plane threshold, and keep 8-connected clusters.
   - Merge pixels into hits in 1 mm time bins (5 cells).
   - Hit features: strip coordinate u [mm], drift coordinate z [mm], charge, number of pixels, one-hot plane.
2. **Planar edges:** a Delaunay triangulation of each plane in (u, z) space, both directions. Edge feature: Δu, Δz.
3. **Spacepoints.**
   - The strip coordinates of a real 3D point satisfy u_U + u_V + u_W = 0. In each time bin every U/V hit pair
     predicts u_W, and every W hit that matches within a tolerance makes a candidate. Its (x, y) is the
     least-squares solution.
   - A sparse non-negative charge solve prunes the candidates, and their number is capped.
   - Many survivors are still "ghosts" (wrong combinations), which the network has to reject.
4. **Hit ↔ spacepoint edges:** every spacepoint is linked to its three hits, with a one-hot plane feature.
5. **Frame:** all coordinates are taken relative to the charge-weighted spacepoint centroid. This makes the model
   translation-invariant by construction.

A typical MC event has ~200 hits per plane and ~400 kept spacepoints (up to a few thousand). About 80 % of the kept
spacepoints are real; for tracks parallel to the strip plane only about half are. Batches are packed by an edge budget
(400k edges), not by a fixed number of events.

## Model (`scripts/gnn_model.py`, class `Net`)

```
hit features (7) ──MLP──► h_hit (128)          spacepoint features (8) ──MLP──► h_sp (128)
repeat 5×:
    h_hit ← Conv_planar(h_hit, h_hit, Delaunay edges, Δu/Δz)      # within each plane
    h_sp  ← Conv_up(h_hit → h_sp, hit–SP edges, plane one-hot)     # planes → 3D
    h_hit ← Conv_down(h_sp → h_hit, hit–SP edges, plane one-hot)   # 3D → planes (cross-plane context)
heads:  hit class (4)    noise / α / ¹²C / α from ⁸Be
        SP real (1)      real point vs ghost
        SP class (3)     α / ¹²C / α from ⁸Be
        SP offsets (6)   3D vector to the vertex, 3D vector to the end of the SP's own track
```

- **Conv:** messages m_ij = MLP([x_i, x_j, e_ij]) · σ(gate([x_i, x_j, e_ij])), mean-aggregated; residual update
  x_j += MLP([x_j, m̄_j]).
- **Size:** 1.6 M parameters, hidden size 128, 5 iterations.
- **Losses** (summed with equal weights):
  - cross-entropy on hit classes;
  - binary cross-entropy on real vs ghost;
  - cross-entropy on spacepoint classes (real spacepoints only);
  - smooth-L1 on the offsets (real spacepoints of contained events).

### From votes to an event (`estimate_A`, `be_ends`)

Every real spacepoint gives a vote: its position plus its predicted offset. The event estimate is the **densest mode**
of the votes, from a weighted mean-shift with a 2 mm kernel:
- **weights:** p_real² for the vertex, (p_real · p_class)² for the track ends;
- **locality:** both are divided by (1 + |offset|/s)², with s = 5 mm for the vertex and 3 mm for the ends, so points
  close to the target count more;
- **why a mode and not a mean:** a group of misclassified spacepoints forms its own weaker mode instead of pulling
  the estimate. On real data this halves the failures.

The reaction is read from the network's class shares:
- **⁸Be-like:** the α-from-⁸Be share of the real-spacepoint charge is ≥ 0.2. The two ⁸Be-α ends are the two densest
  well-separated modes of the ⁸Be-α votes.
- **¹⁶O-like:** otherwise. The α end and the ¹²C end come from the votes of their classes.

## Training

The network needs per-hit truth, which the standard TPCReco MC output does not have. The MC therefore stores the true
charge of each generated track (a TrackCharge branch). The electronics response and real data noise are applied
track by track (`scripts/make_labels.py`), and every hit takes the class of the track that gives it the most signal.
A spacepoint is real if it lies within 3 mm of a true energy deposit. The samples were produced with
the TPCReco MC chain; `patches/` holds the small changes needed, and `mc_configs/` the configurations.

| model (`runs/`) | training sample | conditions |
|---|---|---|
| **`v1_geant`** (default) | 24k Geant4 events, both reactions, Eγ flat 8.5–11.5 MeV | 130 mbar CO₂, 1764 V, electronics tuned to data, real data noise overlaid (4 noise variants per event) |
| `v1_toy` | the same with the TPCReco toy ionisation (+ straggling) | as above |
| `g190` | 10k Geant4 events, ¹⁶O only | 190 mbar, the conditions of the TPCReco CNN reference MC sample |
| `v0_mirror` | first version, 3.9k toy events × 12 noise variants | 130 mbar |

**Settings:**
- AdamW (lr 10⁻³, weight decay 10⁻⁴) with a one-cycle schedule, 40 epochs, bf16 autocast, gradient clipping at 1.
- About 1.6 h on one NVIDIA L40S.
- Split 80/10/10 by event, so the noise variants of one event never cross splits.
- The checkpoint (`best.pt`) is chosen on the median vertex + α-end error on validation.

**Augmentation:**
- y-mirror (U: u → −u, V ↔ W);
- gain jitter (5 % per plane, 10 % per event);
- real-noise variants.

## Results

All numbers use the default estimator. "σ_rob" is a robust width, 0.741 × IQR.

**Geant4 MC, 130 mbar** (test split, contained ¹⁶O(γ,α)¹²C events, `v1_geant`):

| metric | value |
|---|---|
| hit classification accuracy (all hits) | 99.2 % |
| ghost rejection, ROC AUC | 0.9995 |
| vertex error, median | 0.11 mm |
| α length: bias / σ_rob | −0.01 / 0.49 mm |
| events with α-length error > 3 mm | 2.9 % |
| ¹²C end error, median | 0.30 mm |
| ⁸Be events: both ⁸Be-α ends found / median error | 90 % / 1.0 mm |

**Same events as TPCReco: the 190 mbar CNN reference sample** (889 Geant4 events with TPCReco reconstruction; 480
in the α-length range 30–100 mm used by the CNN; `g190`):

| | GNN | TPCReco |
|---|---|---|
| reconstruction efficiency (all 889 events) | 0.97 | 0.69 |
| vertex error, median | **0.20 mm** | 0.45 mm |
| α length: bias / σ_rob | −0.05 / **0.48 mm** | −0.46 / 0.56 mm |
| ¹²C end error, median | **0.35 mm** | 1.08 mm |
| α-length error > 3 mm (tails) | 4.2 % | **0.6 %** |

**Real data** (HIγS 2022, 130 mbar, 9.85 MeV; 1212 clean events tagged ¹⁶O by both algorithms; no truth, so
detector-level checks):

| | GNN (`v1_geant`) | TPCReco |
|---|---|---|
| Eγ peak width σ_rob, from the reconstructed kinematics | **0.121 MeV** | 0.152 MeV |
| beam-spot width σ_y | **2.89 mm** | 2.95 mm |
| α-length band σ_rob | **4.90 mm** | 5.00 mm |
| transverse-momentum balance, median | 9.0 MeV/c | **6.6 MeV/c** |
| α length differs from TPCReco by > 5 mm | 3.7 % (the same comparison on MC gives 4.4 %) | |

In short:
- **On MC** the GNN is more precise than TPCReco on the vertex and the ¹²C end, and as good on the α length. It has
  more large-error tails.
- **On real data** it is on par with TPCReco, slightly better on most checks.
- **Unlike TPCReco**, it also identifies the reaction (¹⁶O vs ⁸Be: 99.8 % / 96.8 % on MC) and reconstructs all
  three α of ⁸Be events.

## Notebooks: which one shows what, and why their numbers differ

The notebooks use the same model code, but they evaluate **different test samples**. Since 2026-12-15 they all use
the same event estimator (A) for the v1 models. Every notebook starts with the same note, and here is the short
version:

| notebook | model | test sample | TPCReco on the same events |
|---|---|---|---|
| `notebooks/GNN_predict_resolution.ipynb` (default) | `v1_geant` | **Geant4** MC, held-out 10 % of the training simulation (flat Eγ, both reactions, straggling) | no |
| `ELITPC_analysis_GNN_v1_geant.ipynb` | `v1_geant` | **toy-ionisation** MC at Eγ = 9.78 MeV, plus real data | yes |
| `ELITPC_analysis_GNN_v1_toy.ipynb` | `v1_toy` | same as the line above | yes |
| `ELITPC_analysis_GNN.ipynb` (historical) | `v0_mirror`, estimator E0 | same as the line above | yes |

The same model (`v1_geant`, estimator A) on the two samples:

| | Geant4 test (prediction notebook) | toy E9.78 (analysis notebook) | TPCReco on toy E9.78 |
|---|---|---|---|
| vertex σ_rob x / y / z [mm] | 0.08 / 0.08 / 0.06 | 0.10 / 0.09 / 0.07 | 0.21 / 0.20 / 0.19 |
| α end σ_rob x / y / z [mm] | 0.55 / 0.54 / 0.48 | 2.0 / 2.2 / 2.2 | 2.6 / 2.8 / 2.7 |
| α length bias / σ_rob [mm] | −0.01 / 0.48 | −2.87 / 0.30 | −3.44 / 0.26 |

The two samples differ in three ways:
- **The toy sample's α end is wrong by construction.** The toy ionisation leaves the last ~3 mm of the α almost
  uncharged, so both algorithms end ~3 mm early. That causes the −3 mm bias, the ~2 mm α-end resolution and the
  low plotting_functions "efficiency". It is a property of the sample; on Geant4 the GNN α length is unbiased.
- **The toy sample has no range straggling and a single Eγ.** The length scatter around the truth is therefore smaller
  there (0.30 mm) than on Geant4 (0.48 mm).
- **Only the Geant4 sample matches the training simulation** for `v1_geant`.

**Reproducing one notebook in another.** Set `DATASET = "toy130_E9.78"` in the prediction notebook to get the
analysis-notebook numbers. It gives the same 1966 events and the same values, and also draws the TPCReco plots.
Set `ESTIMATOR = "E0"` to see the training-time estimator, which has 1.5–2× larger errors.

Figures quoted in `docs/STUDY_LOG.md` sections 5–8 predate estimator A (they use E0); section 9 has both.

## Known limitations

- **Electronics model.** The GNN learns the simulated detector response. On MC with a different electronics response
  the vertex error grows to 0.6–0.7 mm (TPCReco: ~0.2 mm). Training with a spread of electronics models is the
  planned fix.
- **Flat tracks.** For tracks nearly parallel to the strip plane the spacepoints are ambiguous, and the α end along
  the track degrades (σ_rob ≈ 3 mm for |cos θ_z| < 0.3).
- **Tails.** About 3–4 % of events have > 3 mm α-length errors, against < 1 % for TPCReco on the same MC.
- **¹²C end on data.** On data the ¹²C end is worse than TPCReco's (the momentum-balance check above). The ¹²C
  charge in MC is ~20 % off data.
- **Containment.** The truth "contained" flag of some MC events is wrong: the α leaves the readout area but the event
  is flagged contained. Tighten it when evaluating.

## Repository layout

| path | content |
|---|---|
| `scripts/gnn_model.py` | model, features, losses, inference (`predict`), event estimators (`estimate_A`, `be_ends`), `load_model` |
| `scripts/train_gnn.py` | training script |
| `scripts/build_graphs.py`, `sp_tools.py`, `build_infer.py` | raw image → hits → spacepoints → graph (MC with labels / data) |
| `scripts/make_labels.py` | per-hit MC truth labels |
| `scripts/gnn_datasets.py` | dataset presets (examples, MC, data, CNN reference sample), truth and TPCReco matching |
| `scripts/paths.py` | all directories (repository, models, working area, external inputs), with environment overrides |
| `scripts/dz_tools.py`, `deco_tools.py` | AGET response and deconvolution (232 ns → 80 ns Gaussian), used by `sp_tools.py` |
| `scripts/use_reco_analysis.py` | reader for TPCReco TrackTree files |
| `scripts/quickstart.py` | the quick start below, on the example events |
| `examples/` | 100 example MC events (190 mbar Geant4): labelled graphs, and the raw images of 20 of them |
| `scripts/event_display_tpc.py` | TPCReco-style event display |
| `scripts/gen_mc_*.sh`, `pipeline_*.sh` | MC production |
| `notebooks/GNN_model_and_training.ipynb` | the model and training code explained step by step, with a short demo training |
| `notebooks/GNN_predict_resolution.ipynb` | load a model, predict on a dataset, resolution and efficiency plots as in the TPCReco ML notebooks |
| `notebooks/GNN_event_display.ipynb` | event displays (random, ⁸Be, disagreements with TPCReco, worst cases) |
| `ELITPC_analysis_GNN_v1_*.ipynb` | full comparison with TPCReco in the format of `ELITPC_analysis_ML.ipynb` |
| `runs/<model>/` | trained weights (`best.pt`), training settings (`args.json`), training log, test metrics |
| `error_analysis/REPORT.md` | error analysis and the improvements behind the default estimator |
| `docs/STUDY_LOG.md`, `docs/PROPOSAL.md` | the complete development log (all studies, dead ends, numbers) and the original proposal |
| `patches/`, `mc_configs/`, `external/` | TPCReco MC patch and configs; strip geometry files |

### Quick start

```bash
git clone https://github.com/J-Skwarek/elitpc-gnn.git
cd elitpc-gnn
pip install -r requirements.txt        # PyTorch: pick the CUDA or CPU build from pytorch.org if pip's default does not fit
```

```python
import sys; sys.path.insert(0, "scripts")
import gnn_model as gm, gnn_datasets as gd

model, args = gm.load_model("g190", "best", "cpu")        # or "cuda:0"; models: runs/<name>/
G, meta = gd.load_graphs("example190")                    # 100 example events shipped in examples/
P = gm.predict(model, G)                                   # per event: vtx, aend, cend, bend (8Be ends), sp_cls_frac, ...
T = gd.truth_and_reco(meta, P)                             # truth (t_vtx, t_aend, ...) aligned with P
```

`scripts/quickstart.py` runs exactly this and prints the resolution on the example events (about a minute on a CPU).
Your own events: `gd.load_graphs(dict(images="my_images.npy", geom="130"))`. The images are an (N, 3, 256, 512) array of
raw ADC per (plane U/V/W, strip, time cell), sections summed. The graphs are built once and cached in `infer/`.

**Examples in `examples/`.** These are Geant4 MC events in the conditions of the `g190` model: 190 mbar, test split,
no noise. They are not real data, and raw data are not in the repository.
- `example190`: 100 labelled graphs with truth.
- `example190_images`: the raw images of the first 20 of those events. Loading it runs the full preprocessing: hits,
  deconvolution, spacepoints, graph.

**Paths** (`scripts/paths.py`). Every script takes its directories from there, and you can override each one with
an environment variable:

| variable | default | what |
|---|---|---|
| `ELITPC_GNN_WORK` | the repository | working area: `graphs_*/`, `infer/`, `lab/`, `cnnref/` (the presets other than the examples) |
| `ELITPC_GNN_RUNS` | `runs/` | trained models |
| `TPCRECO_PYTHON` | `../TPCReco/PythonAnalysis/python` | TPCReco `plotting_functions` / `utility_functions`, used by `notebooks/GNN_predict_resolution.ipynb` and the `ELITPC_analysis_GNN*` notebooks |
| `ELITPC_CR` | the original server | TPCReco MC / data images and TrackTrees (`mcdata/`) of the original study |
| `TPCRECO_BUILD` | the original server | TPCReco build for MC production (`make_labels.py`) |

**Notebooks.**
- The notebooks find the repository from their working directory.
- `GNN_predict_resolution.ipynb` needs TPCReco's `PythonAnalysis/python`, from
  [TPCReco](https://github.com/akalinow/TPCReco) branch `devel_AK`. Clone TPCReco next to this repository or set
  `TPCRECO_PYTHON`, and install `requirements-notebooks.txt` (TensorFlow, seaborn, scikit-image).
- To run the notebooks on the examples, set `RUN = "g190"` and `DATASET = "example190"`; for the event display use
  `"example190_images"`.
- The default presets (`geant130_test`, `data130`, ...) need the full samples in `ELITPC_GNN_WORK`. The outputs
  saved in the notebooks come from those samples.

### Not included

- The MC images and graphs (~230 GB); `gen_mc_*.sh` and `pipeline_*.sh` regenerate them.
- Raw data.

MC production (`make_labels.py`, `gen_mc_*.sh`, `pipeline_*.sh`) needs TPCReco with the patch in `patches/`, ROOT and
Geant4. The study scripts (`sp_study.py`, `quality*.py`, `compare_*.py`, `eval_estimators_A.py`, ...) also need the
original MC and data samples (`ELITPC_CR`).
