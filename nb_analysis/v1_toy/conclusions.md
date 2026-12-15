## Conclusions (v1_toy: trained on toy MC with straggling, flat Eγ 8.5–11.5 MeV)

**MC.** This model is trained on the same toy ionisation as the test sample. It therefore reproduces the toy's
"true" α end, including the ~3 mm with almost no charge (see the v1_geant notebook), so its α length is nearly
unbiased here.
- Efficiency (|pull|/d < 0.05) is 0.99, against 0.03 for TPCReco.
- Do not read this as an advantage: it is the toy truth definition, which a real detector cannot see.
- The energy test is mixed. The α-length bias moves from −0.16 mm (9.78) to +0.89 mm (9.85, same electronics) and
  +2.8 mm (9.85, "tails" electronics). Straggling and a flat Eγ did not fully stop the model from using kinematics.

**Data.**
- GNN and TPCReco disagree by more than 5 mm in α length in 27 % of ¹⁶O-tagged events (v1_geant: 11 %).
- The truth-free checks are worse than both TPCReco and v1_geant: Eγ σ 0.194 MeV, band scatter 6.8 mm.

**Conclusion: train on Geant4. This model is kept only as the toy-vs-Geant4 robustness reference.**
