# Technical AI usage

Codex supported the model-training workflow, including dataset preparation, reverse-BFS training labels, CNN implementation, training losses, checkpoint selection, and troubleshooting. Later work included smaller networks, route and frontier objectives, and consistency-loss experiments.

The technical assistance also covered the surrounding experiment code:

- Implementing and checking search algorithms, path validation, and terminal demonstrations.
- Building repeated timing measurements, runtime diagnostics, evidence checks, and result figures.
- Writing correctness tests and resolving dependency and formatting issues.

The experiment settings, checkpoints, training histories, and saved measurements record what was run. The latest audit passed 248 tests and independently checked all 9,600 saved executions in the frozen 120-map test. It did not train another model or collect a new benchmark.

This file summarizes technical assistance. Experiment-specific methods and outcomes are documented in the linked research notes and `docs/development_log.md`.
