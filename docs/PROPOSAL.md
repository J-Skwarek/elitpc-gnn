# GNN reconstruction for ELITPC: proposal (2026-12-14)

Status: proposal. Steps 0 (truth-labelled MC) and 1 (spacepoint study) are done; see `README.md` in this directory.

## 0. Starting point

**Current ML (TPCReco_7_12_26, `PythonAnalysis/`, `MLReconstruction/`)**

- A dense (256 strips × 512 time cells × 3 planes) image, normalised by the event maximum.
- A small CNN with 16×32 pooling regresses 9 absolute numbers: x, y, z of the vertex, the α end and the C end.
- The network has to learn the U/V/W stereo geometry and the time→z mapping on its own, so the result is tied to one pressure and drift velocity (190 mbar / 3332 V).
- Trained on MC gun events only.
- In C++ it gives only a seed (vertex + α direction) for the standard fit. The input image there is unfiltered.

**Environment (checked 2026-12-14)**

- No GPU: there is no `/dev/nvidia*` and no `nvidia-smi`, and `torch.cuda.is_available()` returns False.
- `/home/jovyan/LArGNN/gnn_env` has torch 2.4.0+cu121 and PyG 2.8.1, so a CPU prototype is possible without installing anything.
- `/opt/venv` has TF 2.21, uproot and awkward.
- The CPU budget is ≤ 6 workers at nice 19, and the user's LArGNN runs have priority.
- No MLData or TFRecord files are on disk. We do have digitised 130 mbar MC (`claude_results/mc_data_comparison/mcdata`) and the real 130 mbar data.

## 1. Why the geometry is easier than DUNE's

- All three planes sit in **one anode** and share **one time axis**.
- Strip directions are 0°, −120° and −60° (`geometry_ELITPC_*.dat`, `ANGLES:`). These are three directions 60° apart, with a 1.5 mm pitch.

So a 3D point gives

  u = n_U·(x,y),  v = n_V·(x,y),  w = n_W·(x,y),  t = z / (v_drift · Δt) + t0

and the three strip coordinates obey **one linear constraint** (u − v + w = const, sign convention to check). That is the classic "3-plane triplet" condition. It means:

- Spacepoints = hit triplets (U, V, W) in the **same time cell** (±1) whose strips satisfy the constraint within ±1 pitch. Building them is just a loop over time slices, cheap for events with a few hundred to a few thousand hits.
- The xyz of each spacepoint is **analytic and exact** (the stereo of any two planes gives x and y; t gives z). The network never has to learn the geometry.
- **Ghosts** are the main problem: wrong triplets that happen to satisfy the constraint. They appear when part of a track is parallel to the anode (many strips fire in the same time cell). Short C tracks and the dense vertex region are affected the most. Charge consistency helps: Q_U ≈ Q_V ≈ Q_W, after the U-gain correction of about −17 % that I measured earlier.

## 2. Proposed model: a NuGraph2-style hybrid graph

**Nodes**

- **Planar nodes**: one per hit (strip, time cell, plane) above threshold. Features:
  - strip and time;
  - charge, normalised per plane (U gain corrected);
  - pulse width in time;
  - a strip-section flag.
- **Nexus nodes**: one per spacepoint candidate. Features:
  - analytic (x, y, z_rel);
  - the 3 charges and their consistency;
  - the multiplicity in its time slice.

**Edges**

- Within each plane: kNN or Delaunay in (strip, time·scale), as in NuGraph.
- Planar ↔ nexus: each spacepoint is connected to its 3 hits.
- Optionally, nexus ↔ nexus kNN in 3D.

**Message passing**

Alternate rounds, as in NuGraph2:
1. planar → planar,
2. planar → nexus (combine the 3 views),
3. nexus → planar (push 3D consistency back to the hits).

We'd use 4–6 rounds with 32–64 hidden units. That is well under 1M parameters, which is fine on CPU.

**Heads**

1. **Hit semantics** (planar nodes): α, carbon/oxygen recoil, noise. Later, the 2α from ⁸Be. This gives per-plane segmentation, which TPCReco's dE/dx fit could use directly.
2. **Ghost filter** (nexus nodes): is this a real spacepoint? This replaces the hand-tuned charge-consistency cut.
3. **Geometry** (nexus nodes): rather than regressing 9 absolute numbers from a pooled vector, predict per-node quantities and aggregate them:
   - an offset vector from the node to the vertex and to its own track end, which gives Hough-like voting and a robust median;
   - an "is endpoint" score.

   The vertex, α end and C end are then weighted means of real spacepoint positions plus their offsets.

## 3. Going from UVW to xyz in training

1. **Geometry stays outside the network.** Spacepoints carry analytic xyz, and the network predicts *corrections and offsets* in mm. Pressure and drift velocity enter only through the analytic z = v_d·t. One model should then transfer between 130 and 190 mbar and between drift fields, apart from changes in diffusion and dE/dx.
2. **Use relative z.** The trigger sets t0, so define z relative to the charge-weighted time centroid. Only z differences matter physically (lengths and angles). This matches what `WAWTPC_ML_UVWT` already does by dropping z_vertex.
3. **Use symmetry augmentation.** Rotating xy by 60° permutes the strip families (U→W→V, with sign flips). Together with xy mirror flips and z flips, this gives up to 12× augmentation that is exact in geometry. The exceptions are the strip-section boundaries and the beam axis; the beam direction is a physical prior, so we should either keep it or explicitly randomise it.
4. **Add a differentiable reprojection loss.** Project the predicted 3D endpoints, or the whole track, back to (u, t), (v, t) and (w, t) with the analytic linear map, and compare with the hit charge in each plane. This needs **no truth**, so it can be added on **real data**. It is the most promising way to handle the MC/data mismatches I found: tails, ¹²C quenching, U gain, and diffusion.
5. **Use a physics prior or loss on data.** The beam is monoenergetic, so for ¹⁶O(γ,α)¹²C the reconstructed Eγ should form a narrow peak. The peak width on data is an excellent metric for comparing methods, and it could also serve as a weak loss.

## 4. Truth labels (the missing piece)

MLTree stores only segment endpoints. There is no per-hit truth.

- **Quick option**: label offline by the distance from each spacepoint to the true segments, and assign hits through their spacepoints. This is enough for the ghost head and the geometry head.
- **Proper option**: in the MC digitiser (StripResponseCalculator / GeantSim), keep the per-particle charge fraction on each (strip, time) cell. This is a small C++ change in TPCReco_7_12_26, and it gives clean semantic labels including ⁸Be→2α.
- Training MC should use the calibrated drift-dependent diffusion configs (branch `diffusion_zdep`), with the tails, U gain and quenching added once they are modelled.

## 5. Plan (each step tells us whether the next one is worth doing)

| Step | What | Cost | Decides |
|---|---|---|---|
| 1 | Spacepoint builder in numpy on existing MC and real 130 mbar events; measure SP efficiency/purity versus truth, ghost rate versus track polar angle, and charge consistency | CPU minutes, no ML | Whether the hybrid graph is needed, or whether plain 3D point clouds are clean enough |
| 2 | Non-ML baseline: robust line fit on the filtered SPs, compared with the TPCReco fit and the CNN on the same MC test set | small | A reference to beat |
| 3 | GNN v0 (PyG, CPU, `gnn_env`): ghost + semantic heads only | ~1 h/epoch on 6 cores for 100k events (estimate) | Whether segmentation helps |
| 4 | Add the geometry heads (offset voting); compare vertex, α-length and C-length resolutions, and the Eγ peak width on data | as above | The main result |
| 5 | Reprojection and self-supervised loss on data; export to TorchScript or ONNX for C++ (the current C++ hook is the TF C API only) | larger | Production use |

**Metrics, on the same test set for TPCReco fit, CNN and GNN:**

- MC:
  - vertex residual in 3D;
  - α and C length bias and resolution;
  - α direction resolution;
  - α/C/⁸Be classification accuracy.
- Data:
  - Eγ peak position and width;
  - the long-α population (about 10 %) that is unexplained so far;
  - consistency between the 3 views (reprojection χ²).

## 6. Risks

- **Ghosts**: near-flat tracks (perpendicular to the drift) give many triplets in one time slice. Steps 1–2 measure this before any ML.
- **The C track is a few mm long** (a few strips by a few cells), so its segmentation may be limited by diffusion (σ ≈ 1 mm) rather than by the method.
- **MC/data mismatch**: any MC-trained model inherits the mismatches. The reprojection loss in §3.4 and the Eγ metric on data are the defence.
- **Compute**: without a GPU, model size and sample count must stay small. That is fine for graphs with a few thousand nodes, but there is no room for large hyperparameter scans.
