#!/bin/bash
# v1 training MC, GeantSim ionisation (flat Egamma 8.5-11.5 MeV, both reactions, toy straggling), TPCReco_7_12_26 build_claude. $1 = k, $2 = nev
cd /opt/root && source bin/thisroot.sh
cd /home/jovyan/TPCReco/claude_results/ml_gnn/mc_v1g
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
nice -n 10 /home/jovyan/TPCReco_7_12_26/build_claude/EventSources/mcRunController --input.controllerConfigPath tgg_$1.json \
  --input.fromGenerator true --input.dataFile generator \
  --input.geometryFile /home/jovyan/TPCReco_7_12_26/resources/geometry_ELITPC_130mbar_1764Vdrift_25MHz.dat --input.readNEvents $2 > tgg_$1.log 2>&1
echo "done $1 rc=$?"
