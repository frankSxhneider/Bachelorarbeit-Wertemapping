# Training Notebooks

Sanitized Microsoft Fabric notebook snapshots for the model-related parts of the thesis prototype.
Outputs, execution counts, and Fabric runtime metadata were removed.
The notebooks document the implementation logic but do not include the underlying internal data tables.

## Files

| # | Notebook | Thesis Reference | Purpose |
|---|---|---|---|
| 1 | `value_mapping_feature_engineering.ipynb` | Sec. 4.3 | Builds labelled source–target candidate pairs with lexical, context, and semantic features for value-mapping re-ranking |
| 2 | `value_mapping_training.ipynb` | Sec. 4.3 | Trains and evaluates the 13-feature GBT re-ranking model for value mapping |
| 3 | `scope_selection_feature_engineering.ipynb` | Sec. 4.2 | Builds cross-join training pairs with 9+1 features for scope selection |
| 4 | `scope_selection_training.ipynb` | Sec. 4.2 | Trains and evaluates the GBT scope-selection model |
| 5 | `baseline_comparison.ipynb` | Sec. 5 | Compares single-feature rule-based baselines against the trained GBT models |
