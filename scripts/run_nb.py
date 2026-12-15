"""run_nb.py <notebook>: execute in place with nbclient (python3 kernel)."""
import sys, nbformat
from nbclient import NotebookClient
nb = nbformat.read(sys.argv[1], 4)
NotebookClient(nb, timeout=3600, kernel_name="python3", resources={"metadata": {"path": "/home/jovyan/TPCReco/claude_results/ml_gnn"}}).execute()
nbformat.write(nb, sys.argv[1])
print("executed", sys.argv[1], sum(1 for c in nb.cells if c.cell_type == "code" for o in c.get("outputs", []) if "image/png" in o.get("data", {})), "images")
