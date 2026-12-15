#!/bin/bash
# v1: labels + graphs (variants 0..3) for mc_v1/tg_<k>.root, after its generation finished. $1 = k
set -e
B=/home/jovyan/TPCReco/claude_results/ml_gnn; k=$1
until grep -q "done $k rc=0" $B/mc_v1/run_$k.out 2>/dev/null; do sleep 20; done
cd /opt/root && source bin/thisroot.sh; cd $B
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
nice -n 10 python3 scripts/make_labels.py mc_v1/tg_$k.root lab/tg_$k --seed $((5000+k)) > lab/tg_$k.log 2>&1
mkdir -p graphs_v1
for v in 0 1 2 3; do
  nice -n 10 /home/jovyan/LArGNN/gnn_env/bin/python scripts/build_graphs.py $k $v graphs_v1/g_${k}_${v}.pkl tg > graphs_v1/g_${k}_${v}.log 2>&1 &
done
wait; echo "pipeline done $k"
