# Team ownership and integration

## Participants

List GitHub handles only. Do not include student IDs, grades, accommodations,
or private feedback.
- `@GraceF32` — CDC provisional influenza mortality data pipeline (`flu_deaths.toml`), dataset documentation, and supervised learning case-study notebooks (`01`–`04`)
@xinyingbi, @GraceF32, @eakgit-hub

## Shared core

The team jointly owns dataset selection, data cleaning and validation, project scope, package organization, evaluation standards, and repository integration. Team members are responsible for reviewing pull requests, maintaining consistent algorithm interfaces, and ensuring that notebooks and tests run successfully in the shared Python environment.

## Individual vertical slices

For each participant, record the user or scientific need, interfaces,
tests, documentation, operations, related issues and pull requests, and
dependencies on teammates.
- **`@GraceF32` — CDC Influenza Mortality Pipeline & Supervised Notebooks (`01`–`04`)**
  - **Data & config:** `src/dsm_project/cleaning.py`, `scripts/clean_data.py`, `configs/flu_deaths.toml`, `data/processed/flu_deaths_tidy.csv`, `tests/test_cleaning.py`
  - **Documentation:** `docs/DATASET_CARD.md`
  - **Case studies:** `notebooks/01-linear-regression-flu-deaths.ipynb`, `notebooks/02-logistic-regression-high-burden.ipynb`, `notebooks/03-neural-network-high-burden.ipynb`, `notebooks/04-nearest-neighbors-flu-deaths.ipynb`, `tests/test_notebooks.py`

### @GraceF32
- **Need:** Implement and test the supervised learning algorithms listed below, and apply them to the CDC flu vaccination and mortality data (notebooks in progress).
- **interfaces:** `LogisticClassifier`, `NearestNeighborsClassifier`, `NearestNeighborsRegressor`, `NeuralNetworkClassifier`, and `NeuralNetworkRegressor` in `src/dsm_project/algorithms/student/`, registered as `logistic_classifier`, `knn_classifier`, `knn_regressor`, `neural_network_classifier`, and `neural_network_regressor`. Linear regression uses the template's `BatchLinearRegressor` exemplar.
- **owned files:** (src/dsm_project/cleaning.py, scripts/clean_data.py, configs/flu_deaths.toml, docs/DATASET_CARD.md, and notebooks/01–04)
- **Tests:** `tests/test_student_logistic.py`, `tests/test_student_neighbors.py`, `tests/test_student_neural_network.py`, and `tests/test_student_registry.py`.
- **Documentation:** Case-study notebooks in `notebooks/` (in progress).
- **Related pull requests:** #10.
- **Dependencies on teammates:** Shared data configuration and the merged dataset used by the notebooks.

### @eakgit-hub

- **Need:** Investigate nonlinear relationships in CDC influenza data and evaluate whether ensemble methods improve predictive performance over individual decision trees.
- **Owned interfaces:** Classification and regression trees, random forests, and an additional ensemble method in `src/dsm_project/`.
- **Tests:** `tests/test_tree.py`, `tests/test_forest.py`, and `tests/test_boosting.py`.
- **Documentation:** Case-study notebooks covering tree-based models, ensemble methods, mathematical foundations, model evaluation, and comparisons with trusted implementations.
- **Operations:** Maintain algorithm implementations, verify mathematical correctness, ensure reproducibility, and resolve related testing and integration failures.
- **Related pull requests:** [Insert PR numbers].
- **Dependencies on teammates:** Shared data preprocessing, dataset configuration, evaluation framework, and package interfaces.

### @xinyingbi

- **Need:** Identify underlying patterns and distinct respiratory disease mortality profiles across age groups and seasons using unsupervised learning.
- **Owned interfaces:** PCA, K-means, and DBSCAN implementations in `src/dsm_project/pca.py`, `src/dsm_project/kmeans.py`, and `src/dsm_project/dbscan.py`.
- **Tests:** `tests/test_pca.py`, `tests/test_kmeans.py`, and `tests/test_dbscan.py`, including input validation, mathematical correctness, reproducibility, and comparisons with trusted implementations.
- **Documentation:** `notebooks/05-pca-and-clustering.ipynb`, including data exploration, mathematical models, implementation verification, algorithm comparisons, stability analysis, failure analysis, and conclusions. Contributions to shared project documentation.
- **Operations:** Verify notebook reproducibility, run unit tests and style checks, and resolve continuous integration failures related to the owned implementations and notebook.
- **Related pull requests:** [Insert PR numbers].
- **Dependencies on teammates:** Shared data cleaning, dataset configuration, package structure, and testing infrastructure.

## Integration and conflict history

One important integration decision was to separate reusable algorithm implementations from notebook-specific analysis. Although implementing algorithms directly in notebooks would simplify individual experimentation, maintaining implementations in `src/dsm_project/` allows algorithms to be independently tested, reused, and compared against trusted implementations.

The resulting contract is that notebooks import student-authored algorithms from the package and focus on scientific investigation, visualization, evaluation, and interpretation. Unit tests and continuous integration checks provide evidence that individual contributions remain compatible with the shared repository.

## Maintenance responsibility


State who investigates defects in each component through final review.
- **`@GraceF32`:** Maintains the CDC weekly influenza mortality cleaning script, schema configuration (`configs/flu_deaths.toml`), dataset card (`docs/DATASET_CARD.md`), and supervised case-study notebooks (`01`–`04`).
=======
Each participant is responsible for investigating and resolving defects in their owned algorithm implementations, tests, and notebooks through final review.

Shared components, including data preprocessing, configuration, documentation, and continuous integration infrastructure, are maintained collaboratively. Integration failures are communicated to the relevant component owner and resolved before final submission.
>>>>>>> 8bf764730b8b3578c3827c92864df3b68eae7816
=======
State who investigates defects in each component through final review.
- **`@GraceF32`:** Maintains the CDC weekly influenza mortality cleaning script, schema configuration (`configs/flu_deaths.toml`), dataset card (`docs/DATASET_CARD.md`), and supervised case-study notebooks (`01`–`04`).
Each participant is responsible for investigating and resolving defects in their owned algorithm implementations, tests, and notebooks through final review.

Shared components, including data preprocessing, configuration, documentation, and continuous integration infrastructure, are maintained collaboratively. Integration failures are communicated to the relevant component owner and resolved before final submission.
>>>>>>> 5df32b3de0eba1855315c2cd1e4253ad8f259ea4
