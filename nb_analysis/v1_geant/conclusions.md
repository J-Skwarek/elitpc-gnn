## Conclusions (v1_geant: trained on Geant4 MC, flat Eγ 8.5–11.5 MeV; event estimator A)

**The test MC in this notebook is the toy E9.78 sample, not Geant4.** The toy ionisation puts almost no charge in the
last ~3 mm of the α. From `lab/tg_0` vs `lab/tgg_0` truth, the last 2 mm hold 0.16 % of the α charge in the toy and
2.7 % in Geant4, and the "true" end lies 3.7 mm beyond the 99 % charge point (0.7 mm in Geant4).
- **Both algorithms are ~3 mm short here** (GNN −2.9 mm, TPCReco −3.4 mm) because both stop where the charge stops.
  The α-end resolution of ~2–2.7 mm (x/y/z σ_rob) for both comes from the same gap.
- **The plotting_functions efficiency (|pull|/d < 0.05) is not meaningful on this sample:** GNN 0.58, TPCReco 0.03.
- On Geant4 MC the α length is unbiased for the GNN (`notebooks/GNN_predict_resolution.ipynb`: −0.01 mm,
  σ_rob 0.48 mm) and −0.5 mm for TPCReco (190 mbar CNN reference sample).

**Same events, GNN vs TPCReco** (1966 contained ¹⁶O events):

| | GNN | TPCReco |
|---|---|---|
| vertex σ_rob x / y / z | 0.10 / 0.09 / 0.07 mm | 0.21 / 0.20 / 0.19 mm |
| α-length σ_rob (the bias is the toy gap above) | 0.30 mm | 0.26 mm |
| ¹²C-length σ_rob | 0.17 mm | 0.19 mm |

**No memorisation.** The α-length bias is −2.9 mm at both 9.78 and 9.85 MeV, so the model measures the track. The
vertex does depend on the electronics model:

| sample | GNN σ_rob(length) | GNN vertex error | TPCReco vertex error |
|---|---|---|---|
| "best" electronics (as in training) | 0.34–0.36 mm | 0.13–0.17 mm | 0.34 mm |
| "base" / "tails" electronics | 0.30–0.37 mm | 0.56–0.74 mm | 0.21–0.25 mm |

**Real data** (2780 clean α+C candidates; 1212 events tagged ¹⁶O by both algorithms):
- GNN and TPCReco disagree by more than 5 mm in α length in 4 % of the ¹⁶O-tagged events. The same comparison on MC
  gives 4.2 %, so on data they agree as well as on MC.
- Truth-free checks:

| check | GNN | TPCReco |
|---|---|---|
| Eγ peak σ_rob | **0.121 MeV** | 0.152 MeV |
| beam-spot σ_y | **2.90 mm** | 2.95 mm |
| α-length band scatter | **4.84 mm** | 5.00 mm |
| p_T balance (median) | 9.1 MeV/c | **6.6 MeV/c** |

- The GNN is better or equal on everything except the p_T balance, which depends on the ¹²C end; the ¹²C charge in MC
  is ~20 % off data.
- 52 % of the clean data candidates are ⁸Be-like for the GNN, and 47 % for the TPCReco range tag (α range < 49 mm).

(Earlier version of this notebook: estimator E0. It gave an 11 % data disagreement, Eγ σ 0.147 MeV and a vertex σ_rob
of 0.10–0.13 mm on this MC.)
