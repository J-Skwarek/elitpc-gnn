#!/bin/bash
# MC with per-track true charge (TrackCharge branch, TPCReco_7_12_26 branch diffusion_zdep + exporter change). $1 = k, $2 = nev
source /opt/root/bin/thisroot.sh
cd /home/jovyan/TPCReco/claude_results/ml_gnn/mc
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
nice -n 19 ionice -c3 /home/jovyan/TPCReco_7_12_26/build_claude/EventSources/mcRunController --input.controllerConfigPath tc_$1.json \
  --input.fromGenerator true --input.dataFile generator \
  --input.geometryFile /home/jovyan/TPCReco_7_12_26/resources/geometry_ELITPC_130mbar_1764Vdrift_25MHz.dat --input.readNEvents $2 > tc_$1.log 2>&1
echo "done $1 rc=$?"
