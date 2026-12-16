# Team ownership and integration

## Participants

List GitHub handles only. Do not include student IDs, grades, accommodations,
or private feedback.
- `@GraceF32` — CDC provisional influenza mortality data pipeline (`flu_deaths.toml`), dataset documentation, and supervised learning case-study notebooks (`01`–`04`)

## Shared core

Describe decisions, reviews, and integration work owned jointly by the team.

## Individual vertical slices

For each participant, record the user or scientific need, owned interfaces,
tests, documentation, operations, related issues and pull requests, and
dependencies on teammates.
- **`@GraceF32` — CDC Influenza Mortality Pipeline & Supervised Notebooks (`01`–`04`)**
  - **Data & config:** `src/dsm_project/cleaning.py`, `scripts/clean_data.py`, `configs/flu_deaths.toml`, `data/processed/flu_deaths_tidy.csv`, `tests/test_cleaning.py`
  - **Documentation:** `docs/DATASET_CARD.md`
  - **Case studies:** `notebooks/01-linear-regression-flu-deaths.ipynb`, `notebooks/02-logistic-regression-high-burden.ipynb`, `notebooks/03-neural-network-high-burden.ipynb`, `notebooks/04-nearest-neighbors-flu-deaths.ipynb`, `tests/test_notebooks.py`

### @GraceF32
- **Need:** Implement and test the supervised learning algorithms listed below, and apply them to the CDC flu vaccination and mortality data (notebooks in progress).
- **Owned interfaces:** `LogisticClassifier`, `NearestNeighborsClassifier`, `NearestNeighborsRegressor`, `NeuralNetworkClassifier`, and `NeuralNetworkRegressor` in `src/dsm_project/algorithms/student/`, registered as `logistic_classifier`, `knn_classifier`, `knn_regressor`, `neural_network_classifier`, and `neural_network_regressor`. Linear regression uses the template's `BatchLinearRegressor` exemplar.
- **owned files:** (src/dsm_project/cleaning.py, scripts/clean_data.py, configs/flu_deaths.toml, docs/DATASET_CARD.md, and notebooks/01–04)
- **Tests:** `tests/test_student_logistic.py`, `tests/test_student_neighbors.py`, `tests/test_student_neural_network.py`, and `tests/test_student_registry.py`.
- **Documentation:** Case-study notebooks in `notebooks/` (in progress).
- **Related pull requests:** #10.
- **Dependencies on teammates:** Shared data configuration and the merged dataset used by the notebooks.

## Integration and conflict history

Summarize at least one consequential integration decision. Explain competing
intentions, evidence used, and the resulting contract.

## Maintenance responsibility

State who investigates defects in each component through final review.
- **`@GraceF32`:** Maintains the CDC weekly influenza mortality cleaning script, schema configuration (`configs/flu_deaths.toml`), dataset card (`docs/DATASET_CARD.md`), and supervised case-study notebooks (`01`–`04`).