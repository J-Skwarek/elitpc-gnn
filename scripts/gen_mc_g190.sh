#!/bin/bash
# 190 mbar MC in the conditions of the CNN gun sample (resources/montecarlo_2prong_gun_PEventTPC.json) + TrackCharge. $1 = k, $2 = nev
cd /opt/root && source bin/thisroot.sh
cd /home/jovyan/TPCReco/claude_results/ml_gnn/mc_g190
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
nice -n 10 /home/jovyan/TPCReco_7_12_26/build_claude/EventSources/mcRunController --input.controllerConfigPath g190_$1.json \
  --input.fromGenerator true --input.dataFile generator \
  --input.geometryFile /home/jovyan/TPCReco_7_12_26/resources/geometry_ELITPC_190mbar_3332Vdrift_25MHz.dat --input.readNEvents $2 > g190_$1.log 2>&1
echo "done $1 rc=$?"
