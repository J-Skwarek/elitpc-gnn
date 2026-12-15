#!/bin/bash
# 190 mbar CNN-condition sample: labels (no noise, MC charge units, no gains/tails: like the TPCDigitizerSRC gun sample)
# + graphs (ELITPC_GEOM=190) for mc_g190/g190_<k>.root after its generation finished. $1 = k
set -e
B=/home/jovyan/TPCReco/claude_results/ml_gnn; k=$1
until grep -q "done $k rc=0" $B/mc_g190/run_$k.out 2>/dev/null; do sleep 20; done
cd /opt/root && source bin/thisroot.sh; cd $B
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 ELITPC_GEOM=190
nice -n 10 python3 scripts/make_labels.py mc_g190/g190_$k.root lab/g190_$k --seed $((7000+k)) --nonoise --scale 1 --gains 1,1,1 --cscale 1 --ttail 0,40 --stail 0,20 > lab/g190_$k.log 2>&1
mkdir -p graphs_g190
nice -n 10 /home/jovyan/LArGNN/gnn_env/bin/python scripts/build_graphs.py $k 0 graphs_g190/g_${k}_0.pkl g190 > graphs_g190/g_${k}_0.log 2>&1
echo "pipeline done $k"
