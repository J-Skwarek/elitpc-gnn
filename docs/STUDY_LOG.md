# ML / GNN groundwork: MC with per-hit truth and the spacepoint study (2026-12-14)

See `PROPOSAL.md` for the GNN plan. This directory holds steps 0–1 of that plan: truth-labelled MC and the spacepoint
feasibility check on MC and on real 130 mbar / 1764 V data. All of it ran on CPU (no GPU in this image).

## 1. MC with the true particle for every pixel

**C++ (TPCReco_7_12_26, branch `diffusion_zdep`, see `CHANGES_claude.md` there).**
- The new `TrackCharge` exporter option writes the true charge of every generator track per (plane, section, strip, cell).
- The digitizer already kept per-track maps for `Track3DBuilder`; they are now exported as flat vectors that uproot can read.
- Check: the per-track charges add up exactly to the event charge.

**Generation.**
- `mc/tc_{0..3}.json`, run with `scripts/gen_mc.sh`.
- 4 × 1000 events, 130 mbar / 1764 V, Eγ = 9.78 MeV, ¹⁶O + ⁸Be mix.
- Calibrated drift-dependent diffusion.
- About 6 ev/s per core.

**Electronics and labels: `scripts/make_labels.py`.**
- This is the MC-vs-data "best" model (scale, plane gains, ¹²C quenching, spatial leak, 232 ns AGET plus slow tail, real noise events).
- It is applied **to each track separately**; every step is linear. ¹²C quenching is now exact, applied to the CARBON_12 track only.
- Outputs in `lab/` (~3.5 GB per 1000 events):
  - `_img`: observed image;
  - `_sig`: true signal;
  - `_lab`: dominant track per pixel, −1 = no signal;
  - `_frac`: purity of that label;
  - `_truth.npz`: reaction type, track pid/start/stop/E, all SimHits.
- Track 0 is the primary α. In ⁸Be events tracks 1–2 are the two ⁸Be α.
- Speed: about 0.2 s/event.

## 2. Spacepoint study (`scripts/sp_tools.py`, `sp_study.py`, `summary.py`, `make_figs.py`)

**Method.**
- Per-time-cell common-mode subtraction, then deconvolution (232 ns → 80 ns Gaussian).
- Hits: pixels above 4.5σ of the deconvolved noise, in clusters of ≥5 pixels.
- Triplets in each time cell with |u_U + u_V + u_W| ≤ 1.5 mm.
  - The strip directions sum to zero, so every true point satisfies u_U + u_V + u_W = 0.
  - (x, y) comes from a 3-plane least-squares fit; z from the cell (0.2 mm/cell).
- Classical ghost filter: per-cell non-negative charge solving (NNLS, as in Wire-Cell).

**Truth.**
- MC: distance to the nearest true SimHit.
- Proxy usable on both MC and data: distance to the track lines. In MC these are the true lines; on data they are the TPCReco vertex→ends, AGET delay corrected.
- In MC the proxy agrees with the SimHit truth for 100 % of spacepoints. That is what makes the data comparison possible.

**Samples.** 3541 MC and 2824 data events with all tracks/endpoints inside the active volume. Text table: `sp/summary.txt`.

### Results

| | MC | data |
|---|---|---|
| hits per event, U/V/W (median) | 855 / 948 / 950 | 787 / 988 / 977 |
| spacepoint candidates per event (median) | 5871 | 6121 |
| after charge solving | 1934 | 1909 |
| hit charge used by ≥1 spacepoint (U/V/W) | 100 / 99.8 / 99.8 % | 100 / 99.8 / 99.8 % |
| true ionisation within 3 mm of a spacepoint, α / recoil | 99.5 % / 98.4 % | – |
| purity (within 3 mm), median event, all / after NNLS | 0.93 / 0.975 | 0.83 / 0.90 (vs reco lines) |

**Purity depends almost entirely on the α polar angle** (`fig/sp_purity_vs_angle.png`). Columns are all candidates / after NNLS:

| \|cos θ_z\| | events (MC) | MC truth | data (vs TPCReco lines) |
|---|---|---|---|
| 0.0–0.1 | 331 | 0.38 / 0.66 | 0.29 / 0.52 |
| 0.1–0.2 | 364 | 0.57 / 0.84 | 0.52 / 0.77 |
| 0.2–0.3 | 390 | 0.71 / 0.92 | 0.66 / 0.85 |
| 0.3–0.5 | 668 | 0.86 / 0.96 | 0.80 / 0.89 |
| 0.5–0.7 | 711 | 0.96 / 0.98 | 0.88 / 0.91 |
| 0.7–1.0 | 1077 | 0.99 / 0.99 | 0.92 / 0.93 |

### What this means

1. **Spacepoints work on this detector.**
   - The geometry is exact (fitted z offset ≈ 0) and nearly all hit charge is used.
   - Spacepoints cover the true ionisation for both the α and the short recoil.
   - Data and MC give the same numbers of hits and spacepoints within a few percent.
2. **Ghosts are a flat-track problem.**
   - For tracks within ~12° of the anode plane (|cos θ_z| < 0.2, about 20 % of events), all strips of a track segment fire in the same time cell. The triplet condition then fills a parallelogram in x–y (`fig/sp_event_displays.png`, row 2), and purity drops to 0.3–0.6.
   - Per-cell charge solving fixes the intermediate angles (0.71 → 0.92 at 0.2–0.3) and helps but **does not fix the flattest tracks** (0.38 → 0.66): one time slice is a tomographically underdetermined 2D problem.
- (The first version skipped the solve in time bins with > 400 candidates. Those results are in `sp_v1_densefallback/`; a sparse bounded solver now handles those bins.)
   - Most ghosts (71 %) are built from hits of the *same* track; < 0.1 % involve noise hits.
   - Breaking the ambiguity needs context from neighbouring time cells and from each plane's 2D track shape. That is exactly what a NuGraph-like hybrid graph (planar edges + nexus nodes) provides, so a **ghost-classification head is needed**, and a plain 3D point cloud is not enough.
3. **Data-specific effect found: a signal-induced common-mode shift.**
   - In the time cells of large flat signals the whole plane's baseline rises: median over all strips +53 ADC on U and +25 on V in one example.
   - After deconvolution this produced dozens of weak fake clusters and ghost islands across the detector. Data flat events had spacepoints up to 70 mm from the track.
   - Per-cell median subtraction (now in `sp_tools.hits`) cut the data flat-event 95 % distance from 72 to 42 mm and raised purity at 0–0.1 from 0.22 to 0.29.
   - A residual remains. **The MC "best" model does not contain this effect**, so it should be added to the digitizer before training (or the same subtraction applied in preprocessing).
   - Results without the subtraction are kept in `sp_nocm/` for comparison.
4. **Data are 5–8 % below MC even for steep tracks.**
   - The distance core is slightly wider: 68 % at 2.26 mm in data vs 2.04 mm in MC.
   - The proxy uses TPCReco lines, which have their own errors (short α < 45 mm: 0.83, versus 0.91 for 45–62 mm). So this is an upper bound on the true MC/data difference.
5. **Charge consistency between planes at pixel level is a weak ghost discriminator** (`fig/sp_qcons.png`). The pixels of a real point sit at different positions in each plane's diffusion profile. Use it as a node feature, not a cut.

### Graph sizes for the GNN

See section 3. At pixel level, data reach 39k candidates at p99 and 91k at most (flat tracks), so the graph must be coarsened and pruned.

## 3. Graph construction and memory (`scripts/graph_study.py`, `graph_summary.py`, `mem_bench.py`, `graph_figs.py`)

Run on CPU only; the GPUs were busy with another job.
- **Graph study** (`graph/graph_summary.txt`): 596 MC events, stratified in |cos θ_z| and including the 10 largest, plus 200 data events (the 20 largest and 180 random).
- **Memory** (`graph/mem_bench.txt`): a NuGraph2-style model with planar, hit→SP, optional SP–SP, and SP→hit edge convolutions. Every message is an MLP with a sigmoid gate; H = 64 and 5 iterations, about 0.5M parameters. Forward + backward + Adam, peak RSS in a fresh process.

### Node definition: rebin hits in time

| time bin | hit nodes/plane (MC) | SP candidates, median / p99 (MC) | data: median / max | SP coverage of true ionisation |
|---|---|---|---|---|
| 0.2 mm (pixel) | 841 | 7314 / 26917 | 6559 / 91168 | 0.991 |
| 0.4 mm | 435 | 3859 / 14333 | 3482 / 49958 | 0.991 |
| 1.0 mm (≈ σ_L) | 191 | 1836 / 6679 | 1642 / 25500 | 0.991 |

- A coarse hit is (strip, bin), with summed charge and charge-weighted time, so z is still known to better than the bin size.
- 1 mm bins cut nodes by 4.4× and spacepoints by 4× with **no coverage loss**.
- Steep-track purity changes from 0.97 to 0.95; a 3 mm cut with coarser z is part of that.

### Planar edges: Delaunay, in scaled (strip, bin) coordinates

| method (1 mm bins) | edges/node | edge purity | track charge outside its largest component | hops across the α track (median) |
|---|---|---|---|---|
| 8-neighbour grid (readout lattice) | 6.5 | 0.949 | 0.0023 | 25 |
| kNN 8, physical mm | 8.0 | 0.944 | 0.0020 | 22 |
| kNN 16, scaled | 16.0 | 0.928 | 0.0010 | 11 |
| radius 2 pitches, scaled | 8.2 | 0.946 | 0.0022 | 23 |
| **Delaunay, scaled** | **5.8** | 0.937 | 0.0014 | **9** |

- **kNN in physical mm breaks at pixel level.** The 0.2 mm time cells are 7× denser than the 1.5 mm strips, so the neighbours are all on the same strip. At 0.2 mm, kNN-8 leaves **12 %** of a track's charge (26 % for flat tracks) disconnected from the rest of the track. You must either scale z (one bin ≈ one pitch) or rebin.
- **The grid lattice is "geometric" but has a small receptive field.** It takes 82 hops along an α at 0.2 mm and 25 at 1 mm, so 5 message-passing iterations see only a fraction of the track.
- **Delaunay (NuGraph's choice)** gives the fewest edges, no fragmentation, and the shortest paths (9 hops at 1 mm). It takes < 1 ms per plane to build.
- Edge purity (0.93–0.96) is about the same for all methods. The impure edges are at the vertex and track crossings, which is what the semantic head has to learn.

### Spacepoint nodes: prune with charge solving, then cap

- The 20 largest data events are all tracks almost parallel to the anode (|cos θ_z| ≈ 0.02). They have 68k–91k pixel-level candidates.
- With 1 mm bins and the sparse non-negative solve, these become **4–7k spacepoints, in < 0.5 s/event**.
- On MC the pruning costs ≤ 0.4 % coverage and raises purity: flat 0.35 → 0.61, steep 0.96 → 0.99 (40 events per class).
- The solver weight should stay a node feature. The GNN ghost head then works on the pruned set.

### Memory: about 11.5 kB per edge (fp32, H = 64, 5 iterations, forward + backward)

| graph | edges | peak |
|---|---|---|
| median event, pixel level (3k hits, 6k SP) | 60k | 0.8 GB |
| pixel level, p99 data (40k SP) | 264k | 4.2 GB |
| same, plus SP–SP kNN-8 | 584k | 6.8 GB (3.4–3.5 GB with bf16 autocast or checkpointing) |
| worst data event, pixel level, plus SP–SP (91k SP) | 1.3M | ≈ 15 GB estimated (4.0 GB measured with checkpointing) |
| batch of 8 median pixel-level events, plus SP–SP | 864k | 8.0 GB |
| H = 128 | | about 1.2–2× the H = 64 value |

- Peak memory is linear in the number of edges (`fig/graph_size_memory.png`).
- Nexus (hit↔SP) edges are 6 per SP, so **spacepoints, not hits, dominate memory**.
- **Proposed setting:** 1 mm bins, Delaunay planar edges, pruned spacepoints, no SP–SP edges at first.
  - Median event: about 600 hits and 400 SPs, so about 6k edges and about 70 MB.
  - Worst data event: about 7k SPs and 1.2k hits, so about 50k edges and about 0.6 GB.
  - SP–SP kNN-8 would roughly double these numbers.

### OOM safeguards for the GPU run

The L40S cards currently show ~23 GB of 46 GB in use by another job. The plan is:

1. Batch by an **edge budget**, not by a fixed number of events. For example, 500k edges ≈ 6 GB fp32; this is a sampler that packs events until the budget is reached.
2. A hard cap on SPs per event (for example 10k, keeping the highest solver weight), as a guard; the pruned data never exceed 7.1k at 1 mm.
3. bf16 autocast, which halves activation memory, plus optional checkpointing per iteration.
4. Log `torch.cuda.max_memory_allocated` each step, and as the first GPU job do a dry run of forward + backward on the 20 largest data events.

The CPU RSS numbers are close to activation memory. On the GPU, add the CUDA context (~0.5 GB) and allocator fragmentation (assume +30 %).

## 4. Event cleaning (`scripts/quality.py`, `quality2.py`, `quality_gallery.py`, `clean.py`)

**Method.**
- Per-event quality features for all 4000 labelled MC events and all 2894 data events. They cover hits, clusters, pruned 1 mm spacepoints, plane-charge balance, time and strip extent, saturation, common-mode amplitude, noise RMS, dead channels, and stray clusters; MC events also get truth containment and label consistency.
- Each candidate class was inspected in event galleries (`quality/gal_*.png`) before cuts were fixed.
- Flags and keep-masks: `quality/clean_{mc,data}.npz` (`fidx`, `i`, `flags`, `keep_*`). Counts: `quality/clean_summary.txt`.

**MC (training).**

| flag | events | what it is |
|---|---|---|
| EMPTY (< 50 spacepoints or < 30 hits in a plane) | 113 (2.8 %) | vertex or tracks outside the readout; only a blob or noise is left. All are also UNCONTAINED or NOISE |
| NOISE (> 20 % of hit charge without true signal) | 26 | no signal in the active area; hits come from noise-event hot spots |
| UNCONTAINED | 459 (11.5 %) | a track leaves the active volume |
| TIME_EDGE / EDGE / IMBALANCE | 45 / 9 / 32 | hits at the window or strip edges; one plane is missing most of the track (outside the narrower U coverage). Almost all are also uncontained |

- `keep_seg` = 3887 events (97 %), for hit/spacepoint labelling and the ghost head.
- `keep_reg` = 3534 events (88 %; ¹⁶O 2034, ⁸Be 1500), for endpoint regression.
- `SimTrack::IsFullyContained()` is always false in this chain, so containment is computed from start/stop points.

**Data (validation / domain checks).**

| flag | events | what it is |
|---|---|---|
| RECO_OUT | 70 (2.4 %) | TPCReco endpoints missing or outside the active volume |
| EDGE | 89 (3.1 %) | track reaches the outermost strips (leaves the readout area, often along U, which covers only ±98 mm) |
| TRUNCATED | 9 | steep track running out of the 512-cell time window (α end missing) |
| PILEUP | 3 | a second, time-separated deposit (one clear random coincidence), or a track starting before the trigger at the readout edge with no vertex (background α) |
| ARTIFACT (flag only) | 49 | flat tracks with strong residual cross-talk smear across strips plus slow-tail streaks |
| SATURATED (flag only) | 153 | pixels ≥ 3700 ADC in Bragg peaks of flat tracks. Real signal, kept |

- `keep_eval` = 2780 events (96 %).
- No empty, dead-channel, plane-wide noise-burst or abnormal-noise events were found in this sample:
  - noise RMS away from tracks lies between 13.8 and 15.6 (U) and between 10.7 and 13.1 ADC (V, W);
  - there are 0 dead strips.
- This sample was preselected (eventType 3, charge > 10⁵) by `mcdata/scripts/extract_data.py`, so empty and noise events never reached it.

**The real MC/data difference is at the hit level, not the event level.**
- Data have about 10× more stray hits outside the main track: p90 130 vs 13 per event, ~1 % of the charge.
- Most are thin streak fragments along single strips: the slow pulse plateau after large pulses, which lasts to the end of the window. The rest are smear clusters from cross-talk during flat tracks. Its spread across strip groups suggests a common mode per AGET chip, not per plane.
- Removing events does not fix this. The options are:
  1. Add both effects to the MC digitiser (a long plateau tail; per-chip signal-induced cross-talk).
  2. A hit-level preprocessing filter (thin streaks after a pulse on the same strip; per-chip common-mode subtraction, which needs the per-section images, not the section-summed ones).
  3. An explicit "artifact" hit class trained from data side-bands.
- Option 1 is the cleanest for training.

## 5. GNN v0 training (`scripts/build_graphs.py`, `train_gnn.py`)

- **Data:** the 3887 kept MC events (tc_0..3), each with 12 real-noise variants: 46,623 graphs. Split by event (crc32): 80/10/10, so the noise variants of one event never cross between train, validation and test. Validation and test use only variant 0 (the stored image). Test set: 380 events, 352 contained.
- **Invariances:** coordinates are relative to the charge-weighted SP centroid, so the model is translation-invariant by construction. There are no rotations. Augmentation is a y-mirror (U u→−u, V↔W) plus gain jitter (5 % per plane, 10 % per event).
- **Model:** NuGraph2-like. 1 mm time bins, Delaunay planar edges, hit↔SP nexus edges, H=128, 5 iterations, 1.5M parameters. Heads: hit class, SP real/ghost, SP class, SP offsets to the vertex and to its own track end.
- **Run:** two L40S, 60 epochs at 66 s/epoch (≈66 min), 5 GB peak memory. `v0_mirror` (GPU 0) and `v0_nomirror` (GPU 1).
- The OneCycle scheduler overran by one step at the end, because edge-budget packing changes the batch count per epoch. The model was already saved, and the step is now guarded. Test results come from `--eval_only 1` (`test_{best,last}.json`, per-event `test_*_events.npz`).

**Test results, last checkpoint (mirror / no mirror):**

| | mirror | no mirror |
|---|---|---|
| hit accuracy, noise / α / ¹²C / ⁸Be-α | 0.71 / 0.993 / 0.983 / 0.985 | 0.75 / 0.993 / 0.982 / 0.983 |
| ghost AUC | 0.9995 | 0.9994 |
| vertex error, median / 68 % [mm] | 0.14 / 0.23 | 0.14 / 0.25 |
| α end error, median / 68 % [mm] | 0.14 / 0.18 | 0.15 / 0.20 |
| α length bias / robust σ [mm] (true median 56.5 mm) | −0.03 / 0.05 | −0.03 / 0.05 |
| ¹²C end [mm]; ¹²C length bias / σ [mm] | 0.11; −0.03 / 0.08 | 0.11; −0.01 / 0.08 |
| events with vertex error > 1 mm | 1.4 % | 2.0 % |

- **Checkpoint choice:** `best.pt` (minimum summed validation loss, epoch ≈24) is 2–3× worse on positions: vertex 0.29 mm, α length σ 0.15 mm. The classification cross-entropies overfit after epoch ~25, with validation CE rising while train CE falls, but the offset regression improves until the end. Select on regression metrics, or weight the losses, in future runs.
- **Mirror vs no mirror:** the same within statistics on the test set. The mirror run overfits the classification heads less: final validation hit CE 0.043 vs 0.055.
- **Track angle:** flat tracks (|cos θ_z| < 0.1, n=25) have a 2× worse vertex error (0.26 mm) but no catastrophic failures. ⁸Be events have a worse vertex than ¹⁶O events (0.27 vs 0.08 mm), because the two α tracks are similar.
- **Tails:** 2–3 events per run have vertex errors of 7–46 mm, most likely a vertex↔end swap. Not yet inspected.
- **Caveat:** this is closure on the same simulation. The resolution is far below the ~1 mm scale of TPCReco/unfolding, but the network learns the exact MC response, and the known MC–data differences (¹²C charge, U gain, tails, stray hits) are absent here. Treat the numbers as an upper bound. A fair comparison needs TPCReco run on the same MC events, plus data checks: α-length peak width and Eγ.

## 6. GNN v0 vs TPCReco, generalisation, real data (`ELITPC_analysis_GNN.ipynb`)

**Notebook.** `ELITPC_analysis_GNN.ipynb` is a copy of `PythonAnalysis/ipynb/ELITPC_analysis.ipynb`. It makes the same
`plotting_functions` plots (endpoint residuals, length pulls, pull evolution, opening angle, efficiency maps, UVWT)
for the GNN and for TPCReco on the same events. Saved figures are in `nb_analysis/{gnn,tpcreco,...}/fig_png/`.
- **Sample:** `mcdata` E9.78 "best" MC, 4000 events. TPCReco reco comes from the MC-vs-data study. These events are
  independent of the GNN training MC.
- **z frame:** TPCReco z is corrected by the 1.54 mm AGET delay.
- **Pipeline:** `scripts/build_infer.py` → `scripts/infer_gnn.py` → `scripts/compare_lib.py`.
- **Builder:** `scripts/build_analysis_nb.py`.

**Same-event comparison, contained ¹⁶O events reconstructed by both (N = 1966):**

| | GNN | TPCReco |
|---|---|---|
| vertex x/y/z σ_rob [mm] | 0.05 / 0.06 / 0.04 | 0.21 / 0.20 / 0.19 |
| α end σ_rob [mm] | 0.07–0.09 | 2.6–2.8 |
| α length median / σ_rob [mm] | −0.03 / 0.04 | −3.44 / 0.26 |
| ¹²C length median / σ_rob [mm] | −0.06 / 0.09 | −1.79 / 0.19 |
| efficiency, original definition (one-sided pull/L < 0.05) | 1.000 | 0.938 |

**Generalisation, same model, other Eγ, chunk 0:**

| sample | true L | GNN L bias / σ_rob | GNN vtx | TPCReco L bias / σ_rob | TPCReco vtx |
|---|---|---|---|---|---|
| 9.78 best | 58.3 | −0.03 / 0.04 | 0.08 | −3.42 / 0.25 | 0.34 |
| 9.85 best | 60.1 | **−1.67** / 0.07 | 0.68 | −3.48 / 0.28 | 0.34 |
| 9.5 base | 51.9 | +0.38 / **1.68** | 1.07 | −3.83 / 0.20 | 0.21 |

- In this MC the beam is mono-energetic and range straggling is absent (truth α length vs cos θ_beam residual is
  0.001 mm), so the α length is a function of the direction alone.
- v0 learned this: at 9.85 MeV it returns nearly the 9.78 MeV length. **The 0.04 mm resolution is recall, not
  measurement.** TPCReco's bias barely moves.

**Real data, 2780 clean events (1462 tagged ¹⁶O by TPCReco range ≥ 49 mm):**
- The GNN α length differs from TPCReco by more than 5 mm (after the MC offset of +3.4 mm) in **45 %** of the
  ¹⁶O-tagged events, against 4 % on MC.
- The failure rate rises with steepness: 26 / 40 / 55 % for |cos θ_z| < 0.2 / 0.2–0.5 / > 0.5. All 273 events of the
  long-α (> 65 mm) population disagree.
- Event displays (`fig/v0/data_bad.png`, `data_good.png`) show the segmentation fragmenting tracks into C–α–C
  whenever a track does not match the 9.78 MeV training set. Typical cases: long α, real ⁸Be three-prongs tagged
  ¹⁶O, flat or odd-geometry events.

**Tails and noise (MC test set):**
- Only 2 of 352 contained test events have a vertex or end error above 3 mm. Both are ⁸Be events whose vertex region
  is invisible: the pair α's sit at the chamber edge, or the track runs along the V strips
  (`fig/v0/mc_test_tails.png`).
- The "noise" class holds only 428 of 214k hits (0.02 % of the charge). Isolated noise is found 99–100 % of the
  time. The misses are faint hits within 2 mm of a track, where the truth label is ambiguous. **Not a problem on MC.**
- On data the stray hits are mostly labelled as track.

**Consequence:** v0 is not usable on data. Retraining needs MC with:
- a broad Eγ spectrum (e.g. flat 8.5–12 MeV);
- both reactions;
- α range straggling, checked to be actually on in GeantSim;
- data-like stray hits (slow-tail streaks, cross-talk).

Generating it needs the TPCReco environment. Model ideas: select checkpoints on regression metrics, and possibly
predict endpoints as hit or SP heatmaps instead of averaged offsets, so that a learned length prior is harder to
use.

## 7. v1 training samples (made in the TPCReco environment, 2026-12-14)

C++ changes are in `TPCReco_7_12_26` (`CHANGES_claude.md` section 0b): `EProviderUniform` and optional straggling in
`ToyIonizationSimulator`.

| sample | ionisation | Eγ | conditions | events → graphs |
|---|---|---|---|---|
| `mc_v1/tg_*` → `graphs_v1/` | toy + straggling (α 1.5 %, ion 4.5 %, lateral 1 %) | flat 8.5–11.5 MeV | 130 mbar / 1764 V, both reactions, "best" electronics + real noise (4 noise variants) | 24k → 23.5k per variant |
| `mc_v1g/tgg_*` → `graphs_v1g/` | GeantSim (Geant4 11.3.2) | flat 8.5–11.5 MeV | same as above | 24k → 23.5k per variant |
| `mc_g190/g190_*` → `graphs_g190/` | GeantSim + TrackTruncator | Gaus 10 ± 3 MeV | 190 mbar / 3332 V, ¹⁶O only, settings of the CNN gun sample, no noise, MC charge units | 10k → 8.6k |

**The 190 mbar sample matches the CNN reference sample.** `resources/TPCReco_MC_final_sample.root` (889 events, with
TPCReco reco) is extracted to `cnnref/`; checked with `scripts/check_g190_vs_final.py`:

| | reference | `g190` |
|---|---|---|
| time FWHM, flat α | 7.44 cells | 7.45 cells |
| U strip FWHM, steep α | 2.51 | 2.53 |
| z offset vs truth | +1.86 mm | +2.06 mm |
| charge | 1 | 1.12 |

- To get there, `sigmaZ` had to be **0**. The reference sample has no longitudinal diffusion: the old
  `StripResponseCalculator` bug. The first `g190` version, with σ_z = 1.5 mm, had a time FWHM of 15.6 cells.
- The reference α-length distribution is narrower (90th percentile 105 vs 142 mm), probably a selection. Apply the
  same cut at test time.
- The dense `Event/myChargeArray` branch of the reference file is empty; the images are built from the sparse
  `myChargeMap`.

**Python chain:** `ELITPC_GEOM=190` switches `sp_tools` / `graph_study` / `sp_study` to the 190 mbar geometry
(`deco_usecases/geometry_190mbar.npz`, 0.2584 mm per cell). It also sets thresholds in MC charge units and no plane
gains.

**Training:** `train_gnn.py --graphs graphs_v1g` (or `graphs_v1`, `graphs_g190`), with `--select pos` to choose the
checkpoint on position metrics. The file ids in `g["src"]` set the split: tc 0+, tg 100+, g190 200+, tgg 300+.

`scripts/train_cnn.py` is a PyTorch port of the CNN (`getModel_1`). It is **not used**: the user asked not to retrain
the CNN.

## 8. v1 results (GPU, 2026-12-14)

Models: `runs/v1_geant` (Geant4, the main one), `runs/v1_toy` (toy + straggling), `runs/g190` (190 mbar, CNN
conditions). Selected with `--select pos`; 40 / 40 / 60 epochs, about 1.6 h each on one L40S.
Notebooks: `ELITPC_analysis_GNN_v1_geant.ipynb`, `ELITPC_analysis_GNN_v1_toy.ipynb` (built with
`RUN=<run> scripts/build_analysis_nb.py`, executed with `scripts/run_nb.py`; conclusions in
`nb_analysis/<run>/conclusions.md`). Inference: `scripts/infer_run.sh <run>`.

**1. The toy MC α end is wrong, and with it the "TPCReco −3.4 mm" bias.**
- The toy ionisation deposits almost nothing in the last ~3 mm of the α. The last 2 mm hold 0.16 % of the charge
  (Geant4: 2.7 %), and the true end is 3.7 mm beyond the 99 % charge point (Geant4: 0.7 mm).
- The Geant4-trained GNN is short by 3.15 mm on the toy E9.78 sample, just like TPCReco (−3.42 mm).
- TPCReco on Geant4 MC (190 mbar sample) is short by only 0.45 mm.
- So every toy-MC length statement (v0 notebook, earlier MC-vs-data range studies) needs redoing with Geant4.

**2. Energy generalisation** (α-length bias and σ_rob, toy test samples, contained ¹⁶O):

| model | 9.78 best | 9.85 best | 9.85 tails | 9.5 base | vertex error on tails/base |
|---|---|---|---|---|---|
| v0 | −0.03 / 0.04 | −1.67 / 0.07 | −1.74 / 0.07 | +0.38 / 1.68 | 0.44 / 1.07 mm |
| v1_toy | −0.16 / 0.24 | +0.89 / 0.58 | +2.80 / 1.10 | +0.52 / 0.78 | 0.62 / 0.89 mm |
| v1_geant | −3.15 / 0.40 | −3.11 / 0.96 | −1.19 / 1.16 | −1.77 / 0.58 | 1.00 / 1.25 mm |
| TPCReco | −3.42 / 0.25 | −3.48 / 0.28 | −3.93 / 0.20 | −3.83 / 0.20 | 0.25 / 0.21 mm |

- v1_geant no longer memorises: its bias is stable from 9.78 to 9.85 MeV.
- It is still sensitive to the electronics model ("tails"/"base" ≠ training). TPCReco is not.

**3. Real data** (2780 clean events; `scripts/data_checks.py`, ¹⁶O tagged by both algorithms):

| | GNN v0 | GNN v1_toy | GNN v1_geant | TPCReco |
|---|---|---|---|---|
| α length differs from TPCReco by > 5 mm | 45 % | 27 % | **11 %** | (MC: 4.4 %) |
| Eγ peak σ_rob [MeV] | 0.609 | 0.194 | 0.147 | 0.15 |
| beam-spot σ_y [mm] | 4.11 | 3.34 | 3.13 | 2.95 |
| α-length band σ_rob [mm] | 11.7 | 6.8 | 5.6 | 5.0 |
| p_T balance median [MeV/c] | 14.9 | 13.9 | 9.8 | 6.6 |

- On data, v1_geant is on par with TPCReco, not better.
- The Eγ width is probably limited by the beam energy spread (~1.5 %).
- TPCReco is still slightly better on the beam spot and p_T balance.

**4. 190 mbar, CNN reference sample** (`scripts/compare_190.py g190`; 889 Geant4 events, 480 in the CNN α range
30–100 mm):

| CNN range (480 events) | GNN g190 | TPCReco |
|---|---|---|
| efficiency | 1.000 | 0.971 |
| vertex σ_rob x / y / z [mm] | 0.21 / 0.21 / 0.21 | 0.24 / 0.28 / 0.35 |
| ¹²C end, median error [mm] | 0.34 | 1.08 (z offset removed) |
| α length bias / σ_rob [mm] | −0.32 / 1.12 | −0.46 / 0.56 |
| α end error along the track, σ_rob [mm] | 0.91 | 0.52 |
| α end error across the track, median [mm] | 1.09 | 1.10 |
| α end error > 5 mm | 7.1 % | 0.9 % |

- On all 889 events, efficiency is 0.97 for the GNN and 0.69 for TPCReco (TPCReco often finds no ¹²C or α for short
  tracks).
- Across the track, both algorithms have the same 1.1 mm: Geant4 lateral straggling at the stopping point.
- **GNN weakness:** the α end along the track for tracks flat in the drift plane, σ_rob 3.1 mm for |cos θ_z| < 0.3
  (0.7–0.8 mm otherwise). This is the spacepoint ambiguity of flat tracks.
- TPCReco has a constant +7 time-cell (1.8 mm) z offset: the AGET delay.
- UVWT columns in the units of `WAWTPC_ML_UVWT.ipynb` are printed by the script. The CNN column is added with
  `compare_190.py g190 cnn_pred.npz` once its weights are available.

**Next.**
1. Fix flat-track endpoints, e.g. a 2D per-plane endpoint head, or hybrid: GNN seeds/segmentation into the TPCReco
   fit.
2. Train with an electronics-model spread (best/base/tails) for robustness.
3. Redo the MC-vs-data studies with Geant4.

## 9. Plan A: better event estimator, no retraining (2026-12-15)

`scripts/eval_estimators_A.py` (tables below; `error_analysis/estimators_A.pkl`). Implemented as `gm.estimate_A`,
the default of `gm.predict(..., estimator="A")` and of `notebooks/GNN_predict_resolution.ipynb`.

Each spacepoint votes for the vertex and for its own track end. The variants:
- **E0** (as trained): weighted mean of the votes.
- **A1:** local weighting, w / (1 + |offset| / s)², s = 5 mm for the vertex and 3 mm for the ends.
- **A1M:** A1 weights, but the estimate is the densest mode of the votes (weighted mean-shift, h = 2 mm), not
  their mean.
- **A (= A1MC):** A1M plus a ¹²C fallback. With no ¹²C-class spacepoint in a non-⁸Be-like event, the ¹²C end is the
  next α-vote mode within 25 mm of the vertex.

**Why mode seeking.** In the data events where the GNN failed (E_γ arbiter), the ¹²C is classified **α**:
- the α-end mean mixes the α end with the ¹²C end (α 34 mm instead of 55 mm);
- the vertex shifts ~9 mm into the α track.

With mode seeking, those spacepoints form their own, weaker mode and no longer pull the estimate.

**The geometric topology rule (report A3) does not work.** The two ⁸Be α leave in a narrow forward cone, so ⁸Be
looks like one short track (R ≈ 0.97 vs 1.0 for ¹²C). The network's class shares separate the reactions far better
(99.8 % / 96.8 %).

| sample | estimator | vertex med | α-length bias / σ_rob | \|ΔL_α\| > 3 mm | ¹²C end med | ¹²C missing |
|---|---|---|---|---|---|---|
| Geant4 130 test | E0 | 0.189 | −0.07 / 0.735 | 3.0 % | 0.306 | 1.9 % |
| | **A** | **0.107** | **−0.01 / 0.487** | 2.9 % | 0.300 | 1.3 % |
| CNN sample 190 (α 30–100 mm) | E0 | 0.348 | −0.33 / 1.130 | 9.8 % | 0.330 | 3.8 % |
| | **A** | **0.200** | **−0.05 / 0.484** | 4.2 % | 0.354 | 1.2 % |
| | TPCReco | 0.445 | −0.46 / 0.559 | **0.6 %** | 1.081 | 0 % |
| toy E9.85 base / tails (electronics) | E0 | 1.42 / 0.99 | | | | |
| | A | 0.71 / 0.56 (TPCReco 0.25 / 0.21) | | | | |

- **Toy E9.85 "best":** A1 alone widens the α-length σ (0.99 → 1.57 mm, the report's oddity). Mode seeking cures it
  (0.37 mm).
- **190 mbar:** the GNN now beats TPCReco on α length σ as well as on the vertex and ¹²C end. Tails are still worse:
  4.2 % vs 0.6 %.

**Real data**: the same 1212 ¹⁶O-tagged events in each column.

| | TPCReco | GNN E0 | GNN A |
|---|---|---|---|
| E_γ peak σ_rob [MeV] | 0.152 | 0.148 | **0.121** |
| beam spot σ_y [mm] | 2.95 | 3.13 | **2.89** |
| α-length band σ_rob [mm] | 5.00 | 5.65 | **4.90** |
| p_T balance median [MeV/c] | **6.6** | 9.4 | 9.0 |
| α length differs from TPCReco > 5 mm | | 11.6 % | **3.7 %** (MC: 4.4 %) |
| E_γ-flagged GNN failures (46) fixed | | | 52 % |

**Still open:**
- the p_T balance (the ¹²C end on data);
- the electronics sensitivity (vertex 0.6–0.7 mm on mismatched electronics, vs ~0.2 mm for TPCReco);
- tails at 190 mbar (training statistics).

These need retraining and better MC (report plans B and C).

## 9b. All notebooks on estimator A (2026-12-15)

`scripts/infer_A.py <run>` writes `infer/*_<run>_A.npz`, and `build_analysis_nb.py` uses those files
(`EST=E0` gives the old ones back). `ELITPC_analysis_GNN_v1_{geant,toy}.ipynb` were re-run and their conclusions
rewritten. Every notebook now starts with the same "why the numbers differ" note (`scripts/nb_guide.py`): the
remaining differences are the test samples (Geant4 test split vs toy E9.78) and, for the historical v0 notebook, the
model.

Check: the prediction-notebook code run on `toy130_E9.78` reproduces the analysis notebook exactly (1966 events,
vertex σ_rob 0.096 / 0.087 / 0.070 mm, α length −2.87 / 0.304 mm).

| toy E9.78 MC | v1_geant E0 → A | v1_toy E0 → A |
|---|---|---|
| vertex median (E9.78 best) | 0.22 → 0.13 mm | → 0.14 mm |
| α-length bias at 9.85 MeV "tails" | −1.19 → −2.47 mm (now as at 9.78: −2.87) | +2.80 → +0.04 mm |
| data: α length differs from TPCReco > 5 mm | 11 % → 4 % | 27 % → 6 % |
| data: Eγ σ_rob | 0.147 → 0.121 MeV | 0.194 → 0.137 MeV |

- Most of v1_toy's apparent "kinematics recall" with E0 was the estimator.
- v1_geant stays the default: it has no toy end gap, and the narrowest Eγ peak on data.

## 10. Notebooks (`notebooks/`, built by `scripts/build_gnn_notebooks.py [all|predict|train|display]`)

| notebook | what it does |
|---|---|
| `GNN_predict_resolution.ipynb` | load a model, predict on any dataset (presets in `scripts/gnn_datasets.py`, or your own image `.npy`), the resolution / efficiency plots of the existing ML notebooks for the GNN and for TPCReco |
| `GNN_model_and_training.ipynb` | model, features, losses and training loop (code from `scripts/gnn_model.py`); 8-min demo training, full-size commands |
| `GNN_event_display.ipynb` | TPCReco-style displays: raw charge strip vs time cell, ROOT kBird palette, with GNN vertex / α end / ¹²C end, and for ⁸Be-like events (3 α) the two ⁸Be-α ends (`gm.be_ends`); TPCReco (always a 2-prong fit) and MC truth (all tracks); selections 16O / 8Be / random / disagree / flip / no12C / worst / explicit rows |

Modules:
- `scripts/gnn_model.py`: model, inference, estimators E0 and A;
- `scripts/gnn_datasets.py`: datasets, truth + TPCReco, `image_of(src)`;
- `scripts/event_display_tpc.py`: the display.

On the event display, the GNN and truth are drawn 7.7 time cells later than their z, because the raw image includes
the AGET delay.

Display checks (2026-12-15):
- **Orientation:** time on x, strip on y, origin at the bottom, the same as `plotEvent` in the ML notebooks.
- **3-α events:** about half of the clean data α+C candidates are ⁸Be-like (3 α). They used to be drawn as 2-prong;
  the display now shows the two ⁸Be-α ends.
- **`be_ends` on Geant4 MC (⁸Be, contained):** both ends found in 90 % of events, median error 1.0 mm, 0.4 % off by
  more than 5 mm.
- **Opposite α direction:** GNN and TPCReco disagree on 1.2 % of data events, against 0.1 % / 0.0 % (TPCReco / GNN)
  vs truth on MC. In the cases inspected (rows 119 and 227) the charge profile supports the GNN: a high ¹²C + α
  region ends sharply at the vertex, and the Bragg rise sits at the α end.

## Files

| Path | Content |
|---|---|
| `mc/` | configs, logs and `tc_*.root` (SimEvent + PEventTPC + TrackCharge) |
| `lab/` | labelled images + truth (from `make_labels.py`) |
| `sp/`, `sp_nocm/` | per-event metrics and a 5 % spacepoint sample, with and without common-mode subtraction; `summary.txt` |
| `fig/` | `sp_purity_vs_angle`, `sp_count_vs_angle`, `sp_dline_mc_data`, `sp_qcons`, `sp_event_displays` |
| `graph/` | graph study (`gs_mc.npz`, `gs_data.npz`, `graph_summary.txt`) and `mem_bench.txt` |
| `sp_nocm/`, `sp_v1_densefallback/` | earlier versions of the spacepoint study (without common-mode subtraction / with the dense-solver fallback) |
| `quality/` | per-event quality features (`all_{mc,data}.npz`), flags and keep-masks (`clean_{mc,data}.npz`), `clean_summary.txt`, event galleries `gal_*.png` |
| `scripts/` | everything above |
| `graphs/` | input graphs `g_{file}_{variant}.pkl` |
| `runs/` | training runs: `log.jsonl` (per-epoch validation), `best.pt`/`last.pt`, `test_{best,last}.json`, `test_*_events.npz`; `broken_heads/` = first attempt with the 1-wide head bug |
| `infer/` | inference graphs (`mc_*`, `data_*`, `E*_c0_*` pkl) and GNN predictions (`*_v0_mirror*.npz`) |
| `ELITPC_analysis_GNN.ipynb`, `nb_analysis/` | GNN-vs-TPCReco copy of the ELITPC analysis notebook and its saved figures |
| `fig/v0/` | event displays: data disagreements / agreements, MC test tails |
