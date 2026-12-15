#!/bin/bash
# copy the shareable part of ml_gnn (code, notebooks, reports, figures, trained weights; no MC images / graphs)
# into a standalone git repo folder. Usage: scripts/export_repo.sh [dest]   (default /home/jovyan/elitpc-gnn)
set -e
SRC=/home/jovyan/TPCReco/claude_results/ml_gnn; CR=/home/jovyan/TPCReco/claude_results
DST=${1:-/home/jovyan/elitpc-gnn}
mkdir -p $DST
cd $SRC
for d in scripts notebooks fig nb_analysis graph; do          # fresh copy, no caches / checkpoints
  command rm -rf $DST/$d
  tar --exclude=__pycache__ --exclude=.ipynb_checkpoints -cf - $d | tar -xf - -C $DST
done
cp ELITPC_analysis_GNN*.ipynb $DST/
mkdir -p $DST/docs; cp README.md $DST/docs/STUDY_LOG.md; cp PROPOSAL.md $DST/docs/PROPOSAL.md   # the repo README.md is kept
mkdir -p $DST/error_analysis $DST/quality $DST/runs $DST/mc_configs $DST/external $DST/patches
cp error_analysis/REPORT.md error_analysis/*.png error_analysis/*.npz $DST/error_analysis/
cp quality/clean_data.npz quality/clean_mc.npz quality/clean_summary.txt $DST/quality/
for r in v1_geant v1_toy g190 v0_mirror; do
  mkdir -p $DST/runs/$r; cp runs/$r/{args.json,best.pt,log.jsonl} $DST/runs/$r/; cp runs/$r/test.json $DST/runs/$r/ 2>/dev/null || true
  cp runs/$r.out $DST/runs/ 2>/dev/null || true
done
cp mc/tc_1.json mc_v1/tg_0.json mc_v1g/tgg_0.json mc_g190/g190_0.json $DST/mc_configs/ 2>/dev/null || true
cp $CR/deco_usecases/geometry_130mbar.npz $CR/deco_usecases/geometry_190mbar.npz $DST/external/
( cd /home/jovyan/TPCReco_7_12_26 && git diff > $DST/patches/TPCReco_diffusion_zdep.patch
  cp CHANGES_claude.md $DST/patches/ 2>/dev/null; cp MonteCarlo/config/montecarlo_2prong_130mbar_*_diffusion.json $DST/mc_configs/ )
echo "exported to $DST: $(du -sh $DST | cut -f1)"
