# Route-locality metrics

`diagnostics/entanglement_deepdive/compute_per_seed_tables.py` computes Tables 7 and 8.
Run it from the `landmark/` folder, as described in `landmark/README.md`.

- `artifacts/noise_partition_samples/`: 8,192 teacher samples per method and seed.
- `artifacts/hidden_entanglement/`: MLP-level inputs of Table 7 (Jacobian and counterfactual).
- `diagnostics/entanglement_deepdive/`: the reference tables, as LaTeX and CSV.
