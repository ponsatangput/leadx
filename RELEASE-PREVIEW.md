# LeadX v0.6.0-alpha.1 Research Preview
Python package version: `0.6.0a1`. Opt in with `from leadx.preview import MultiViewBackbone`. Existing `LeadX`, `LeadXClassifier`, and `LeadXBackbone` behavior is unchanged.

## Try it
In a clean terminal in the extracted kit (Python 3.11+ is required):
```sh
python -m venv .venv-preview
```
Activate it: macOS/Linux `source .venv-preview/bin/activate`; Windows PowerShell `.\.venv-preview\Scripts\Activate.ps1`. If PowerShell activation is disabled, use `.\.venv-preview\Scripts\python.exe` instead of `python` in the following commands.
```sh
python -m pip install leadx-0.6.0a1-py3-none-any.whl
python multiview_preview.py
```
The synthetic demo fits one backbone and transforms one candidate pool, then uses both with two separate sets of positive seeds. It saves/loads the reference backbone and checks that rankings match.

## API contract
- Provide a Polars frame containing only pre-observation features, no labels or IDs. Declare columns in order and split them into two nonempty groups. They cannot overlap. Transform requires the same names, order and dtypes. This preview does not automatically choose the feature groups.
- `fit(reference)` builds 12 global RP trees plus 6 per group at depth 10. Call `fit_task(seed_rows)` for each target, using the unique 0-based row indices of confirmed positives in the reference frame. Heads use the same frozen vectors and reference population. Call `transform(candidates)` once and reuse its codes with each head. `head.shortlist(codes, k)` returns batch row offsets, highest score first, ties resolved by input order. Scores are evidence for ranking, not class probabilities.
- `backbone.save(new_directory)` stores the reusable reference backbone, not task heads or labels. Reload under the same Polars version. Reference bundles may expose data-derived information; do not publish real-population bundles and only load files you trust. Recreate batch codes after loading. This experimental format/API may change.

## What has and has not been shown
- This is an experimental first-stage retrieval option, not a fraud decision engine or a universal replacement for XGBoost. In two Criteo reserve blocks at 1:10,000, with 20 positives exposed to each model, LeadX recalled 51.1% in 5,000 candidates vs 41.2% for the tested PU-naive XGBoost at the same K. XGBoost reached 50.9% at 10,000 candidates. At 1:1,000 and K=5,000 the comparison was 49.2% vs 39.2%. The prevalence was simulated by downsampling positives. The comparator is one fixed, shallow XGBoost configuration, not a tuned baseline; this is not evidence of superiority over tuned XGBoost. The [v0.5.0 benchmark retraction](https://github.com/ponsatangput/leadx/releases/tag/v0.5.0) stands.
- The multi-view recipe did not consistently win on independent KuaiRand randomized impressions versus Logistic Regression or XGBoost. No general accuracy or end-to-end speed guarantee.
- The kit contains no benchmark rows, personal data, pretrained reference codes, model bundle, or credentials.
