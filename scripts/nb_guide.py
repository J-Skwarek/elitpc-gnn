"""The 'how this notebook relates to the others' note, shared by all notebooks (build_gnn_notebooks.py,
build_analysis_nb.py) and the README, so that the explanation of why the numbers differ is the same everywhere."""

GUIDE = """> **Why the numbers differ between notebooks.** Each notebook evaluates a **different test sample**, and the oldest
> one uses an older model. The model and the code are the same everywhere else.
>
> | notebook | model | event estimator | test sample | TPCReco on the same events |
> |---|---|---|---|---|
> | `notebooks/GNN_predict_resolution.ipynb` (default config) | `v1_geant` | A | **Geant4** MC, 130 mbar: the held-out 10 % of the training simulation (flat Eγ 8.5–11.5 MeV, both reactions) | no (TPCReco was not run on it) |
> | `ELITPC_analysis_GNN_v1_geant.ipynb` | `v1_geant` | A | **toy-ionisation** MC, 130 mbar, Eγ = 9.78 MeV (4000 events, ¹⁶O only in the plots) + real data | yes |
> | `ELITPC_analysis_GNN_v1_toy.ipynb` | `v1_toy` | A | same as the line above | yes |
> | `ELITPC_analysis_GNN.ipynb` (historical) | `v0_mirror` (last.pt) | E0 | same as the line above | yes |
> | `notebooks/GNN_event_display.ipynb` | any | A | any | if available |
>
> - **Toy-ionisation sample (analysis notebooks):** the toy simulation puts almost no charge in the last ~3 mm of the
>   α. **Both** algorithms stop where the charge stops, so on this sample:
>   - the α end is ~3 mm short and its resolution is ~2.5 mm, for the GNN and for TPCReco alike;
>   - the plotting_functions "efficiency" (|ΔL|/L < 5 %) is low.
>
>   That is a property of the sample, not of either algorithm. Geant4 has no such gap: on Geant4 MC the α length is
>   unbiased (GNN) or −0.5 mm (TPCReco, 190 mbar sample). `v1_geant` is also used here outside its training simulation
>   (toy instead of Geant4), and `v1_toy` inside it.
> - **Geant4 test split (prediction notebook):** the same simulation and electronics as the training, so it is the
>   in-distribution resolution of the model.
> - **Event estimator:** how the per-spacepoint votes become one point per event.
>   - **A:** the densest mode of locally weighted votes, the default.
>   - **E0:** their plain weighted mean, used during training; it has about 1.5–2× larger errors.
>
>   Set `ESTIMATOR = "E0"` in the prediction notebook to see it.
> - **Selection:** contained ¹⁶O(γ,α)¹²C events. The analysis notebooks also require a TPCReco result, so their plots
>   compare the same events; the prediction notebook requires only the GNN result.
> - **To reproduce an analysis-notebook number in the prediction notebook,** set `DATASET = "toy130_E9.78"`, which is
>   the same toy sample, with TPCReco.
"""
