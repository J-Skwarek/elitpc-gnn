"""Where the GNN code finds its files. Every script imports its paths from here.

  REPO      the repository (the parent of scripts/)
  RUNS      trained models, runs/<model>/{best.pt,args.json}            env ELITPC_GNN_RUNS, default REPO/runs
  GEOM_DIR  strip geometry files geometry_{130,190}mbar.npz              REPO/external
  WORK      working area: graphs_*/, infer/, lab/, cnnref/, quality/...   env ELITPC_GNN_WORK, default REPO
            (the MC images and graphs, ~230 GB, are not in the repository; point WORK to where they are)
  CR        inputs of the original study that are not in the repository: mcdata/ (TPCReco MC and data images,
            TrackTrees), only used by the presets that need them         env ELITPC_CR
  TPCRECO_PYTHON  TPCReco's PythonAnalysis/python (plotting_functions, utility_functions), used by the notebooks
            env TPCRECO_PYTHON, default ../TPCReco/PythonAnalysis/python next to the repository
  TPCRECO_BUILD   a TPCReco build (MC production in make_labels.py)      env TPCRECO_BUILD
"""
import os

SCRIPTS = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(SCRIPTS)
RUNS = os.environ.get("ELITPC_GNN_RUNS", os.path.join(REPO, "runs"))
GEOM_DIR = os.path.join(REPO, "external")
WORK = os.environ.get("ELITPC_GNN_WORK", REPO)
CR = os.environ.get("ELITPC_CR", "/home/jovyan/TPCReco/claude_results")
TPCRECO_PYTHON = os.environ.get("TPCRECO_PYTHON",
                                os.path.join(os.path.dirname(REPO), "TPCReco", "PythonAnalysis", "python"))
TPCRECO_BUILD = os.environ.get("TPCRECO_BUILD", "/home/jovyan/TPCReco_7_12_26/build_claude")


def geometry(geom="130"):
    """path of the strip geometry file: geom "130" (130 mbar / 1764 V) or "190" (190 mbar / 3332 V)."""
    return os.path.join(GEOM_DIR, f"geometry_{geom}mbar.npz")
