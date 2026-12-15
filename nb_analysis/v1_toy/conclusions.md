## Conclusions (v1_toy: trained on toy MC with straggling, flat Eγ 8.5–11.5 MeV; event estimator A)

**MC.** This model is trained on the same toy ionisation as the test sample. It therefore reproduces the toy's
"true" α end, including the ~3 mm with almost no charge (see the v1_geant notebook), and is nearly unbiased here:

| | GNN v1_toy | TPCReco |
|---|---|---|
| vertex σ_rob x / y / z | 0.08 / 0.09 / 0.08 mm | 0.21 / 0.20 / 0.19 mm |
| α end σ_rob x / y / z | 0.08 / 0.08 / 0.07 mm | 2.6 / 2.8 / 2.7 mm |
| α length bias / σ_rob | −0.16 / 0.14 mm | −3.44 / 0.26 mm |
| efficiency (\|pull\|/d < 0.05) | 0.99 | 0.03 |

- **Do not read this as an advantage over TPCReco.** The toy truth puts the α end where a real detector sees no
  charge, and this model learned that definition. On Geant4 MC it is expected to be ~3 mm too long (not measured here).
- **It measures rather than recalls:**

| sample | α-length bias | α-length σ_rob |
|---|---|---|
| 9.78 MeV, "best" electronics | −0.17 mm | 0.15 mm |
| 9.85 MeV, "best" electronics | −0.11 mm | 0.18 mm |
| 9.85 MeV, "base" / "tails" electronics | +0.18 / +0.04 mm | 0.33 / 0.21 mm |
| 9.5 MeV, "base" electronics | +0.24 mm | 0.34 mm |

- The vertex error rises from 0.14 to 0.38–0.40 mm with the "base" electronics.
- With the earlier estimator (E0) the 9.85 MeV "tails" bias was +2.8 mm, so most of that apparent kinematics recall
  was the estimator, not the network.

**Data** (2780 clean α+C candidates; 1125 tagged ¹⁶O by both algorithms):
- GNN and TPCReco disagree by more than 5 mm in α length in 6 % of the ¹⁶O-tagged events (MC: 4.3 %; E0 gave 27 %).
- The GNN's α length is ~3.3 mm longer than TPCReco's on both MC and data: the toy end definition.
- Truth-free checks:

| check | v1_toy | v1_geant | TPCReco |
|---|---|---|---|
| Eγ peak σ_rob | 0.137 MeV | 0.121 MeV | 0.149 MeV |
| beam-spot σ_y | 2.92 mm | 2.90 mm | 2.97 mm |
| α-length band scatter | 4.86 mm | 4.84 mm | 5.03 mm |
| p_T balance (median) | 7.8 MeV/c | 9.1 MeV/c | 6.6 MeV/c |

(The v1_geant column is from its notebook, 1212 tagged events; the v1_toy and TPCReco columns are on these 1125 events.)

**Conclusion.** With estimator A the toy-trained model is usable on data. The Geant4-trained `v1_geant` remains the
default because its track ends follow the physical charge (no 3 mm toy gap) and its Eγ peak is narrower. `v1_toy` is
kept as the toy-vs-Geant4 robustness reference.
