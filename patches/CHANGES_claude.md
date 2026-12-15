# Changes made by Claude in this checkout

Last updated: 2026-12-14.

## Summary

- **Branch:** `diffusion_zdep`, created from `origin/devel_AK` at `46cc339` (Merge PR #54).
- **Nothing is committed.** `git status` shows the files below as untracked.
- **Source changes: small MC features (2026-12-14, sections 0 and 0b below)**, for ML training samples: per-hit truth labels, a flat beam-energy spectrum and optional range straggling in the toy simulator. Everything else is configuration: the drift-dependent diffusion model was already on `devel_AK`; I only added config files with calibrated values.
- `.ipynb_checkpoints/` at the root was created by Jupyter, not by me.

## 0. Source change: per-track true charge in the MC output (`TrackCharge` branch)

`git diff` (3 files, +33 lines, no behaviour change unless requested):
- `MonteCarlo/Modules/EventFileExporter/EventFileExporter.{h,cpp}`: if `"TrackCharge"` is listed in
  `EventFileExporter.EnabledBranches`, the `TPCData` tree gets flat branches `tc_track, tc_dir, tc_sec, tc_strip, tc_cell`
  (short) and `tc_q` (float). These hold the true charge of every generator-level track per (strip, time cell), as made
  by the digitizer *before* electronics and noise. `tc_track` indexes `SimEvent` tracks. The branches are flat vectors,
  so uproot reads them directly.
- `MonteCarlo/UtilsMC/src/RunController.cpp`: the per-track charge maps (`ModuleExchangeSpace::trackPEvt`, filled by
  `TPCDigitizerRandom`/`TPCDigitizerSRC`) were only enabled when `Track3DBuilder` was in the sequence. They are now
  also enabled when the exporter asks for `TrackCharge`.
- Check (50 events): the per-track charges add up exactly to the event charge (`PEventTPC`). ⁸Be events give 3 α
  tracks, and 16O events give α + ¹²C.
- Usage: `/home/jovyan/TPCReco/claude_results/ml_gnn/mc/tc_*.json`. Electronics, noise and per-pixel labels:
  `claude_results/ml_gnn/scripts/make_labels.py`.
- Rebuilt in `build_claude` (`make mcRunController`).
- Note: `SimTrack::IsFullyContained()` is only set when `TrackTruncator` runs. In this chain it is always false, so use
  a geometric check instead.

## Files added

### 1. Calibrated MC configurations (`MonteCarlo/config/`)

All five configs use `TPCDigitizerRandom` with the drift-dependent model already on `devel_AK`:
σ² = σ0² + D²·d, where d is the drift distance from the GEM plane in cm (`driftGEMZ` defaults to the drift-cage Zmin, −98 mm).
The module chain is Generator → ToyIonizationSimulator → TriggerSimulator → TPCDigitizerRandom → EventFileExporter.
`TPCDigitizerSRC` is present but not used in that chain. It is left at its defaults (σ = 1.0, peakingTime 0).

| File | Purpose | Geometry | Eγ (MeV) | D_T / D_L (mm/√cm) | σ0_T / σ0_L (mm) |
|---|---|---|---|---|---|
| `montecarlo_2prong_130mbar_1764V_diffusion.json` | 16O(γ,α)12C, 130 mbar, 1764 V (90 V/cm) | `geometry_ELITPC_130mbar_1764Vdrift_25MHz.dat` | 9.5 | 0.2647 / 0.2675 | 0.481 / 0.541 |
| `montecarlo_2prong_130mbar_1568V_diffusion.json` | same, 1568 V (80 V/cm) | `..._1568Vdrift_25MHz.dat` | 10.3 | 0.2747 / 0.2860 | 0.476 / 0.471 |
| `montecarlo_2prong_130mbar_1372V_diffusion.json` | same, 1372 V (70 V/cm) | `..._1372Vdrift_25MHz.dat` | 10.05 | 0.2893 / 0.2968 | 0.483 / 0.444 |
| `montecarlo_2prong_250mbar_3332V_diffusion.json` | 16O(γ,α)12C at 250 mbar, 3332 V (170 V/cm) | `geometry_ELITPC_250mbar_12.5MHz.dat` | 9.5 (placeholder) | 0.197 / 0.206 (D_L assumed) | 0.358 / 0.358 |
| `montecarlo_1prong_250mbar_3332V_source_diffusion.json` | vertical 5 MeV α from the cathode, like the June 2021 IFJ source runs | `geometry_ELITPC_250mbar_12.5MHz.dat` | – (particle gun, cosθ ∈ [−1, −0.995]) | 0.197 / 0.206 (D_L assumed) | 0.358 / 0.358 |

At 130 mbar and the beam height (d ≈ 9.8 cm, 1764 V), these give σ_T ≈ 0.96 mm and σ_L ≈ 1.00 mm.

**Where the numbers come from:**
- **130 mbar:** `diffusion_zdep.ipynb`, 2022 HIgS runs at the three drift voltages.
  - Statistical error on D is about ±0.003–0.004, systematic about ±0.009.
  - σ0 is known only to about ±0.1 mm.
- **250 mbar:**
  - D_T comes from `diffusion_zdep_250mbar.ipynb`, using the 2021 vertical α-source runs: 0.197 ± 0.004 (stat) ± 0.010 (syst).
  - D_L **was not measured**. 0.206 assumes the same D_L/D_T ratio as at 130 mbar.

Both notebooks are in `/home/jovyan/TPCReco/claude_results/`. The method is described in the report (`claude_results/report/findings_report.pdf`, sections "How the diffusion is measured" and "Diffusion as a function of drift distance").

**Beam energies in the 130 mbar configs:**
- They were chosen so that the MC α track lengths match the data. They are **not** the e-log values.
- For 1764 V, the e-log gives 9.85 MeV, but all fitted ranges are about 11 % shorter than the tables predict, so 9.5 MeV reproduces the lengths.
- The 1568 V and 1372 V runs have α tracks longer than their e-log energies (9.16 / 8.86 MeV) allow. This is unexplained.

### 2. Build directory `build_claude/`

`build_claude/build.sh` configures and builds this branch:

```
cmake .. -DCMAKE_BUILD_TYPE=RelWithDebInfo -DCMAKE_CXX_FLAGS=-Wno-error=overloaded-virtual \
  -DBUILD_GEANT_MODULE=ON -DBUILD_TEST=ON \
  -DGeant4_DIR=/usr/local/lib/cmake/Geant4 -DROOT_DIR=/opt/root/cmake
make -j2
```

It runs under `nice -n 19 ionice -c3`.

- `-Wno-error=overloaded-virtual` is needed with this compiler.
- RelWithDebInfo (`-O2`) runs `mcRunController` without the `-O3`-only abort seen in the old checkout.
- Logs are in `cmake.log` and `make.log`.
- The configs above were run from this build.

## Upstream fixes this work relies on (already on `devel_AK`, not mine)

- Drift-dependent diffusion (`driftDiffusionT/L`, `driftGEMZ`) in `TPCDigitizerRandom` and `TPCDigitizerSRC` (A. Kalinowski, 24 Nov 2026).
- `de1e73b`: `StripResponseCalculator` σ_z fix. Longitudinal diffusion was missing from the 232 ns response tables.
- `e915c1b`: `RunIdParser` buffer fix. This is the likely cause of the old `stoi` abort at `-O3`.

## Caveats and how to use

- The configs contain `@CMAKE_INSTALL_PREFIX@` placeholders, like the repo's own examples.
  - Run them from an install, or replace the placeholders with source paths (`<repo>/resources/...`, `<repo>/MonteCarlo/...`).
  - The geometry must point to `resources/`, not `build_claude/resources`.
- σ0 is the width at the GEM plane **before** the electronics.
  - `TPCDigitizerRandom` adds no AGET response, so fold it in separately when comparing with data.
  - `TPCDigitizerSRC` with peakingTime 232 does include the response; it can use the same D, σ0 if switched into the chain.
- **250 mbar 2-prong config:**
  - The beam energy (9.5 MeV) is a placeholder.
  - The 12.5 MHz geometry matches the 2021 source runs, not necessarily the April 2022 HIgS 250 mbar beam run.
- The σ_L² growth with d curves slightly upward compared with the linear model, and the validation χ² is above 1. See the caveats section of the report.
- A running MC-vs-data comparison may add more configs here. This file will be updated if it does.

## To keep these changes

To keep these changes, commit the configs on this branch:

```
git add MonteCarlo/Modules/EventFileExporter MonteCarlo/UtilsMC/src/RunController.cpp; git add MonteCarlo/config/*_diffusion.json CHANGES_claude.md
git commit
```

`build_claude/` should not be committed.

## 0b. Source change: flat Eγ provider and optional straggling in `ToyIonizationSimulator`

Both are off by default, so existing configs give identical events (+54 lines in 4 files).
- **`EProviderUniform`** (`MonteCarlo/EventGenerator/{include/TPCReco/EProvider.h,src/EProvider.cpp}`): a flat
  photon-energy spectrum between `minE` and `maxE` [MeV].
  - Purpose: ML training samples. With a single Eγ the α length is an exact function of the emission angle, and a
    network learns that instead of measuring the track end (`claude_results/ml_gnn/README.md` section 6).
- **`ToyIonizationSimulator`** has three new optional keys:
  - `RangeStragglingAlpha` and `RangeStragglingIon`: relative Gaussian σ of the range of ALPHA tracks and of heavier
    ions. The mean Bragg curve is stretched to the drawn range with the same total deposit.
  - `LateralStraggling`: σ of a sideways end-point offset as a fraction of the range, growing as (depth/range)³.
  - Before this change the toy put every track end exactly at vertex + table range × direction, with no straggling.
- **Checks** at 130 mbar (`RangeStragglingAlpha` 0.015, `RangeStragglingIon` 0.045, `LateralStraggling` 0.01):
  - α length relative spread at fixed Eγ and angle: 0.0135 (toy) vs 0.0156 from `GeantSim` (Geant4 11.3.2, 50 events).
  - ¹²C: 0.069 (with 0.06) vs 0.046 in Geant4, hence 0.045 in the configs.
  - Note: the GeantSim α ranges are about 8 % shorter than the `IonRangeCalculator` tables used by the toy at the same
    energy (53.6 vs 58.4 mm at Eγ = 9.78 MeV, ¹⁶O events). Not investigated.
- **Configs:** `claude_results/ml_gnn/mc_v1/tg_*.json` (130 mbar, flat 8.5–11.5 MeV, both reactions).
  `claude_results/ml_gnn/mc_g190/g190_*.json` (190 mbar, the generator/GeantSim/TrackTruncator settings of
  `resources/montecarlo_2prong_gun_PEventTPC.json` from the CNN training sample, with `TPCDigitizerRandom` σ 1.5 mm
  instead of `TPCDigitizerSRC` and per-track truth).
- `git add` for these: `MonteCarlo/EventGenerator/include/TPCReco/EProvider.h MonteCarlo/EventGenerator/src/EProvider.cpp MonteCarlo/Modules/ToyIonizationSimulator/ToyIonizationSimulator.{h,cpp}`
