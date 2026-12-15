## Conclusions (v1_geant: trained on Geant4 MC, flat Eγ 8.5–11.5 MeV)

**The test MC in this notebook is the toy E9.78 sample, not Geant4.** The toy ionisation puts almost no charge in the
last ~3 mm of the α. From `lab/tg_0` vs `lab/tgg_0` truth, the last 2 mm hold 0.16 % of the α charge in the toy and
2.7 % in Geant4, and the "true" end lies 3.7 mm beyond the 99 % charge point (0.7 mm in Geant4).
- That is why this GNN, and TPCReco, are about 3 mm short here: both stop where the charge stops.
- **TPCReco's −3.4 mm α-length bias seen with v0 is a toy-MC artefact, not a TPCReco problem.** On Geant4 MC (the
  190 mbar CNN reference sample, `scripts/compare_190.py`), TPCReco's α-length bias is −0.45 mm.
- The plotting_functions efficiency (|pull|/d < 0.05) is therefore not meaningful on this sample for either
  algorithm.

**No more memorisation.** The α-length bias is −3.15 mm at 9.78 MeV and −3.11 mm at 9.85 MeV, so the model measures
the track. Its resolution does depend on the electronics model, though:

| sample | GNN σ_rob(length) | GNN vertex error |
|---|---|---|
| "best" electronics (the training model) | 0.4–1.0 mm | 0.2–0.3 mm |
| "tails" / "base" electronics | 0.6–1.2 mm | 1.0–1.25 mm |

TPCReco stays at 0.2–0.3 mm on every sample. The network still leans on the exact pulse shape.

**Real data:**
- GNN and TPCReco disagree by more than 5 mm in α length in 11 % of ¹⁶O-tagged events (v0: 45 %; MC: 4.4 %).
- The truth-free checks are now on par with TPCReco, not better:

| check | GNN | TPCReco |
|---|---|---|
| Eγ peak σ | 0.147 MeV | 0.152 MeV |
| beam-spot σ_y | 3.13 mm | 2.95 mm |
| α-length band scatter | 5.6 mm | 5.0 mm |
| p_T balance | 9.8 MeV/c | 6.6 MeV/c |

The Eγ peak width is probably limited by the HIγS beam energy spread for both algorithms (~1.5 %), so the beam-spot
and p_T checks are the discriminating ones.
