Error-analysis steps (run from ml_gnn/ with python3, in this order; results in error_analysis/REPORT.md):
- ea0_predict: v1_geant predictions with per-hit output -> error_analysis/pred_*.pkl (input of ea1, ea2, ea6, ea7)
- scripts/error_analysis.py (written by the parallel session): estimator / oracle study, outputs in error_analysis/estimators_*.txt
- ea1: in-distribution Geant4 MC errors binned by noise variant, |cos z|, alpha / 12C length, cos theta_beam
- ea2: MC vs data input statistics and model confidence (-> error_analysis/shift_ev.pkl)
- ea3: per-SP raw outputs -> event estimators E0 (current) and local weighting 1/(1+|offset|/s)^p
  (-> error_analysis/estimators_all.pkl)
- ea4: estimator tables on MC (130 / 190 / CNN sample / toy) and the truth-free data checks
- ea5: who is wrong when GNN and TPCReco disagree (E_gamma arbiter; validated with truth on MC)
- ea6: hit-class fractions and event displays of the data events where the GNN is wrong
- ea7: failure-mode features (no 12C class, 8Be-class charge, out-of-track charge) in data vs MC
- ea8: local weighting on the electronics-variant samples (E9.85 base / tails, E9.5 base)
