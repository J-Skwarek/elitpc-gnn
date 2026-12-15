# GNN error analysis (v1_geant / g190, 2026-12-15)

Scripts: `scripts/ea/` (steps ea0–ea8, see its README) and `scripts/error_analysis.py` (estimator / oracle study).
Figures: `error_analysis/data_gnn_wrong.png`, `error_analysis/data_agree.png`.

## 1. How good is it on MC?

**130 mbar Geant4 test split** (in-distribution: same generator as training, events never seen). 4756 contained
¹⁶O(γ,α)¹²C events (4 noise variants × 1189):

| | current estimator (E0) | local weighting s = 3 mm (no retraining) |
|---|---|---|
| vertex, median 3D error | 0.18 mm | **0.11 mm** |
| α end, median 3D error | 1.47 mm | **0.85 mm** |
| α end along the track, σ_rob | 0.70 mm | 0.49 mm |
| α end across the track, median | 1.22 mm | 0.69 mm |
| α length bias / σ_rob | −0.04 / 0.74 mm | −0.04 / **0.50 mm** |
| ¹²C end, median | 0.31 mm | 0.30 mm |
| ¹²C length σ_rob | 0.42 mm | 0.36 mm |
| \|Δ α length\| > 3 mm | 3.0 % | 3.0 % |
| efficiency (prediction exists) | 100 % | 100 % |

- **Uniform performance.** It is the same for all 4 real-noise variants, all beam angles, and α lengths 30–200 mm.
- **Where it is weaker:**
  - tracks flat in the drift plane (|cos θ_z| < 0.3): tails 4–6 % vs 2.3 %, vertex 0.23 vs 0.17 mm;
  - short α (15–30 mm): 12 % tails;
  - long α (> 80 mm): vertex 0.28 mm.
- **Tails** (|Δ length| > 3 mm) are 78 % too short. They are not α/¹²C swaps (3 %) and not class confusion.

**What limits it** (`scripts/error_analysis.py`, oracle estimators):
- Perfect ghost rejection (O1) or perfect SP classes (O2) change nothing. The classification is essentially perfect
  on MC.
- **The limit is the aggregation.** Every SP predicts the vertex/end offset and all are averaged. SPs far from the
  point predict it worse, and down-weighting them gives the gain in the right column.
- So the "1.1–1.2 mm transverse α-end floor" stated earlier is **not** physics: it falls to 0.6–0.7 mm with local
  weighting.

**190 mbar, the CNN reference sample** (Geant4, α 30–100 mm, 480 events; TPCReco z offset removed):

| | GNN g190 E0 | GNN g190 s = 3 mm | TPCReco |
|---|---|---|---|
| vertex median | 0.35 mm | **0.22 mm** | 0.45 mm |
| α length bias / σ_rob | −0.32 / 1.12 | −0.25 / **0.59** | −0.46 / 0.56 |
| \|Δ α length\| > 3 mm | 9.8 % | 7.3 % | **0.6 %** |
| ¹²C end median | 0.34 mm | 0.36 mm | 1.08 mm |
| efficiency (all 889 events) | 97 % | 97 % | 69 % |

The g190 model was trained on only 6.9k events. Its tails sit at long α (> 80 mm: 14 % tails), which is a
training-statistics problem.

## 2. Does the MC–data discrepancy still matter? Yes, for a few percent of events.

**The inputs now look alike.** Median hits per event, SP/hit ratio, hit charge, pixel width and plane gain ratios
of data agree with the tuned MC within 1–5 % (ea2). The network's hit-class confidence on data is only slightly lower.

**But data has failure modes that MC does not have.** When GNN and TPCReco disagree on the α length (> 5 mm), each
algorithm's own E_γ (from the α length and angle; the beam is mono-energetic) shows which one is wrong. On MC, this
arbiter is validated with truth.

| | disagree | GNN off-peak | TPCReco off-peak | both off | unclear |
|---|---|---|---|---|---|
| toy MC 9.78 MeV (truth: GNN wrong 48 %, TPCReco wrong 90 %) | 4.1 % | 5 | **70** | 5 | 2 |
| **data** | 8.6 % | **46** | 2 | 18 | 38 |

On MC, TPCReco is the one that fails. On data, the GNN fails, in about 4 % of ¹⁶O events (46 of 1212), where it
gives an α about 16 mm too short. Those events have:

1. **¹²C classified as "α from ⁸Be"**:
   - 57 % of them have no ¹²C-class charge (MC: 2 %);
   - across all ¹⁶O-tagged data, 2.6 % of the charge is called ⁸Be-α, against 0.06 % in MC (40×);
   - the vertex region of real data looks different from the MC (known: ¹²C charge −20 %, broad tails).
   - With no ¹²C SPs, the estimator used to return the event's charge centroid as the ¹²C end. **Fixed
     2026-12-15** (parallel session): `gnn_model.predict(..., min_weight=0.05)` now returns NaN for a track end
     whose class weight is below the threshold. That affects 23 of 1189 contained ¹⁶O events on the Geant4 test set
     and 1524 of 2894 data events, mostly ⁸Be events. All numbers in this report were computed before the fix.
2. **Out-of-track charge** (long time streaks on a few strips, probably saturation/undershoot tails of the
   readout): 26 % of them carry > 5 % of their charge more than 10 mm outside the track's time span, against 0 % of
   MC events.
3. Tracks at the edge of the drift volume or of the readout.

**Other symptoms of the shift:**
- **p_T balance** on data: GNN 9.1–9.9 MeV/c vs TPCReco 6.6. On toy MC the GNN is the better one (2.0 vs 4.9).
- **Electronics model.** On the toy MC "base"/"tails" variants, the vertex error is 1.0–1.4 mm with E0 and
  0.5–0.7 mm with s = 3, against 0.2 mm on "best" and 0.21–0.25 mm for TPCReco.
- **Unexplained oddity:** on E9.85 "best", local weighting widens the α-length spread (0.99 → 1.51 mm). Check this
  before making s = 3 the default.

**On the ~90 % of data where nothing goes wrong, the GNN is as good as TPCReco or better** (truth-free checks,
1212 ¹⁶O events, local weighting s = 5):

| | TPCReco | GNN E0 | GNN s = 5 |
|---|---|---|---|
| E_γ peak σ_rob | 0.152 MeV | 0.147 | **0.121** |
| beam spot σ_y | 2.95 mm | 3.14 | **2.94** |
| α-length band σ_rob | **5.0 mm** | 5.65 | 5.55 |
| p_T balance median | **6.6 MeV/c** | 9.8 | 9.2 |
| disagreement > 5 mm | — | 11.6 % | 9.3 % |

## 3. Plan, by expected gain per effort

**A. No retraining (hours).**
> **Status 2026-12-15: done** (parallel session; `README.md` section 9, `scripts/eval_estimators_A.py`).
> - What it does: local weighting + mode seeking (mean-shift, h = 2 mm), and a ¹²C fallback; it is now the default
>   in `gnn_model.predict` (`estimator="A"`).
> - Results: Geant4 130 vertex 0.107 mm, α-length σ 0.487 mm; CNN sample α-length σ 0.48 mm (TPCReco 0.56), tails
>   4.2 % (TPCReco 0.6 %); data E_γ σ 0.121 MeV, disagreement 11.6 → 3.7 %. Mode seeking also fixes the
>   E9.85 "best" oddity.
> - The A3 geometric topology rule was tested and rejected (the ⁸Be α pair is a narrow forward cone).
1. Make local weighting the default estimator: w ∝ (p·p_cls)² / (1 + |offset|/s)², s = 3 mm for endpoints, 5 mm
   for the vertex. This roughly halves the vertex error, α-length σ and electronics sensitivity.
2. Missing-class fallback. Done: NaN plus a flag (`min_weight`). Still to do: for two-prong events, fall back to
   the ⁸Be-α SPs near the vertex as the ¹²C end.
   `gnn_model.predict(..., local_s=3)` already provides the local weighting of A1 as an option.
3. Add an event-level consistency rule: a 2-prong topology (one long + one short track) cannot contain ⁸Be-α hits,
   so relabel them as ¹²C.

**B. Retraining with the same graphs (≈ 2 h on 2 GPUs).**
1. Learn the aggregation instead of hand-tuning it. Predict a per-SP uncertainty σ for each offset (Gaussian NLL
   loss) and weight by 1/σ², or use an attention-pooling head per target.
2. Add an event-level reaction head (¹⁶O vs ¹²C(γ,α)⁸Be) so hit classes follow the event topology.
3. Train longer (v1_geant was still improving slowly at epoch 40).

**C. MC fidelity, the main lever for real data (days; TPCReco environment for generation).**
1. **Electronics-model spread** in training: mix the best / base / tails variants per event (`make_labels.py`
   options), so the network does not rely on the exact pulse shape.
2. **Data artefacts:**
   - saturation clipping with the real undershoot/tail per channel, measured from saturated data channels;
   - overlay of real out-of-track streaks (cut from data events) as an augmentation, labelled noise.
3. **¹²C / vertex region:** Geant4 with calibrated ¹²C charge (quenching ~0.8, already in make_labels), diffusion
   and broad tails. Check data–MC agreement of the vertex-region charge profile directly.
4. **190 mbar:** generate ~50k events (currently 10k) for a fair CNN comparison; long-α tails need more statistics.

**D. Using the data itself (weeks).**
- Weak supervision on data: penalise physics inconsistencies (E_γ off-peak, p_T imbalance).
- Self-training on events where GNN and TPCReco agree.
- Domain-adversarial training on hit embeddings.

**E. Evaluation gaps.**
- Run TPCReco (makeTrackTree) on the Geant4 130 mbar test MC: there is no MC benchmark for TPCReco at 130 mbar
  without the toy α-end artefact.
- Keep the E_γ arbiter and the failure-mode counters (8Be-class charge, out-of-track charge) as data-quality
  monitors after each retraining.
