# Operations and incident response

## Service objectives

The project is intended to support reproducible machine learning experiments and educational analysis of publicly available CDC data.

- **Availability:** The package and notebooks should be accessible through the GitHub repository and executable in the documented Python environment.
- **Latency:** Model training, prediction, and notebook execution should complete within a reasonable time on a standard development machine.
- **Throughput:** The system should support batch analysis of the complete cleaned datasets without requiring specialized computing resources.
- **Freshness:** Dataset versions and retrieval dates should be documented. Results should be regenerated when underlying datasets or preprocessing procedures change.
- **Model quality:** Student-authored implementations should produce mathematically valid results and demonstrate comparable performance to trusted reference implementations where appropriate.

Because the project is primarily an educational and analytical tool, no formal production availability or latency guarantees are established.

## Logs and metrics

The project uses experiment outputs, notebook results, and GitHub Actions logs to support diagnosis and reproducibility.

The following information should be recorded where applicable:

- Git commit identifiers and algorithm versions.
- Dataset versions, feature definitions, and preprocessing configurations.
- Model hyperparameters and random seeds.
- Input validation failures and execution errors.
- Training and execution times.
- Regression and classification evaluation metrics.
- PCA explained variance and reconstruction error.
- Clustering silhouette scores, cluster sizes, and noise observations.
- Comparisons between student-authored and trusted implementations.

Secrets, credentials, private information, and sensitive raw records must not be included in logs or committed to the repository.

## Alerts and diagnosis

| Signal | Threshold | Owner | First diagnostic command | Likely causes |
|---|---|---|---|---|
| Unit test failure | At least one failed test | Algorithm owner | `uv run pytest -q` | Implementation error or incompatible changes |
| Style check failure | At least one violation | Contributor | `uv run ruff check src tests scripts` | Formatting, unused variables, or coding errors |
| Notebook contract failure | At least one failed contract test | Notebook owner | `uv run pytest tests/test_repository_contract.py -q` | Unfinished prompts or incorrect kernel metadata |
| Data validation failure | Unexpected schema or invalid observations | Data owner | Inspect dataset columns and preprocessing outputs | Missing values, schema changes, or incorrect data types |
| Model quality degradation | Unexpected deterioration relative to a documented baseline | Algorithm owner | Rerun the corresponding experiment | Preprocessing changes, implementation errors, or model instability |

Failures should first be investigated by the owner of the affected component. Issues involving shared infrastructure, datasets, or package interfaces should be escalated to the entire team. Unresolved failures should block merging until they are addressed or explicitly documented.

## Deployment and rollback

The Git commit SHA identifies a reproducible version of the project, including source code, tests, notebooks, configuration, and dependency definitions.

Before promoting changes into the main branch, contributors should provide evidence of passing tests, successful style checks, reproducible notebook execution, and appropriate documentation.

The development environment can be reproduced using:

`uv sync`

Repository health can be verified using:

`uv run ruff check src tests scripts`

`uv run pytest -q`

If a merged change introduces a regression, the team can revert the offending commit using:

`git revert <commit-sha>`

Changes to dataset schemas, preprocessing procedures, feature definitions, or algorithm interfaces must be reviewed for compatibility with existing notebooks and tests.

No live production deployment or automated clinical decision-making system is assumed within the current project scope.

## Incident record

### Incident 001: Notebook repository contract failure

**Date:** December 15, 2026

**Timeline:**

1. GitHub Actions executed the automated test suite following repository changes.
2. The test suite reported 128 passing tests and one failing test.
3. The failure output displayed notebook template instructions containing unresolved `STUDENT WORK` prompts.
4. Investigation focused on identifying the affected notebook and determining whether the branch contained the latest completed notebooks.

**Competing hypotheses:**

- A student notebook still contained unfinished template instructions.
- A completed notebook retained the original Definition of Done checklist.
- The documentation branch did not contain the latest notebook changes from the main branch.

**Evidence:**

The CI output displayed remaining template instructions and returned exit code 1.

**Mitigation:**

Identify notebooks containing unresolved prompts, replace unfinished template