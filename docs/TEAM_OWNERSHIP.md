# Team ownership and integration

## Participants

List GitHub handles only. Do not include student IDs, grades, accommodations,
or private feedback.

## Shared core

Describe decisions, reviews, and integration work owned jointly by the team.

## Individual vertical slices

For each participant, record the user or scientific need, owned interfaces,
tests, documentation, operations, related issues and pull requests, and
dependencies on teammates.

### @GraceF32
- **Need:** Implement and test the supervised learning algorithms listed below, and apply them to the CDC flu vaccination and mortality data (notebooks in progress).
- **Owned interfaces:** `LogisticClassifier`, `NearestNeighborsClassifier`, `NearestNeighborsRegressor`, `NeuralNetworkClassifier`, and `NeuralNetworkRegressor` in `src/dsm_project/algorithms/student/`, registered as `logistic_classifier`, `knn_classifier`, `knn_regressor`, `neural_network_classifier`, and `neural_network_regressor`. Linear regression uses the template's `BatchLinearRegressor` exemplar.
- **Tests:** `tests/test_student_logistic.py`, `tests/test_student_neighbors.py`, `tests/test_student_neural_network.py`, and `tests/test_student_registry.py`.
- **Documentation:** Case-study notebooks in `notebooks/` (in progress).
- **Related pull requests:** #10.
- **Dependencies on teammates:** Shared data configuration and the merged dataset used by the notebooks.

## Integration and conflict history

Summarize at least one consequential integration decision. Explain competing
intentions, evidence used, and the resulting contract.

## Maintenance responsibility

State who investigates defects in each component through final review.
