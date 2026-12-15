#!/bin/bash
# infer_run.sh RUN CKPT GPU : run a trained model on every comparison sample (writes infer/*_RUN.npz)
R=$1; C=${2:-best}; G=${3:-0}; P=/home/jovyan/LArGNN/gnn_env/bin/python; cd /home/jovyan/TPCReco/claude_results/ml_gnn
I="$P scripts/infer_gnn.py --run $R --ckpt $C --gpu $G"
$I --out infer/mc_$R.npz infer/mc_{0..3}.pkl
for s in E9.85_c0_best E9.85_c0_base E9.85_c0_tails E9.5_c0_base; do $I --out infer/${s}_$R.npz infer/$s.pkl; done
$I --out infer/data_$R.npz infer/data_{0..9}.pkl
$I --hits 1 --out infer/data_${R}_hits.npz infer/data_{0..9}.pkl
$I --hits 1 --out infer/mc_c0_${R}_hits.npz infer/mc_0.pkl
echo "infer $R done"
