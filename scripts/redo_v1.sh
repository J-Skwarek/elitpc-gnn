#!/bin/bash
# Rerun after the OOM / empty-plane failures (8 CPUs, 32 GB here):
#  1. regenerate mc_g190 with sigmaZ = 0 (the reference sample has no longitudinal diffusion) + 7 toy label files
#  2. g190 labels   3. all graphs (v1g, v1: variants 0-3; g190: variant 0), 8 at a time
B=/home/jovyan/TPCReco/claude_results/ml_gnn; cd /opt/root && source bin/thisroot.sh; cd $B
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
( for k in $(seq 0 9); do echo "scripts/gen_mc_g190.sh $k 1000 > mc_g190/run_$k.out 2>&1"; done
  for k in 0 2 6 10 12 20 23; do echo "nice -n 10 python3 scripts/make_labels.py mc_v1/tg_$k.root lab/tg_$k --seed $((5000+k)) > lab/tg_$k.log 2>&1"; done
) | xargs -P 6 -I{} sh -c "{}"
echo "phase 1 done: g190 gen ok $(cat mc_g190/run_*.out | grep -c rc=0)/10, toy labels $(grep -l 'done lab/tg_' lab/tg_*.log | wc -l)/24"
for k in $(seq 0 9); do echo "env ELITPC_GEOM=190 nice -n 10 python3 scripts/make_labels.py mc_g190/g190_$k.root lab/g190_$k --seed $((7000+k)) --nonoise --scale 1 --gains 1,1,1 --cscale 1 --ttail 0,40 --stail 0,20 > lab/g190_$k.log 2>&1"; done | xargs -P 4 -I{} sh -c "{}"
echo "phase 2 done: g190 labels $(grep -l 'done lab/g190_' lab/g190_*.log | wc -l)/10"
mkdir -p graphs_v1 graphs_v1g graphs_g190
P=/home/jovyan/LArGNN/gnn_env/bin/python
( for k in $(seq 0 9); do echo "env ELITPC_GEOM=190 $P scripts/build_graphs.py $k 0 graphs_g190/g_${k}_0.pkl g190 > graphs_g190/g_${k}_0.log 2>&1"; done
  for v in 0 1 2 3; do for k in $(seq 0 23); do
    echo "$P scripts/build_graphs.py $k $v graphs_v1g/g_${k}_${v}.pkl tgg > graphs_v1g/g_${k}_${v}.log 2>&1"
    echo "$P scripts/build_graphs.py $k $v graphs_v1/g_${k}_${v}.pkl tg > graphs_v1/g_${k}_${v}.log 2>&1"
  done; done ) | xargs -P 8 -I{} sh -c "nice -n 10 {}"
echo "redo finished: graphs v1 $(ls graphs_v1/*.pkl | wc -l)/96, v1g $(ls graphs_v1g/*.pkl | wc -l)/96, g190 $(ls graphs_g190/*.pkl | wc -l)/10"
