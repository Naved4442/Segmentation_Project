# Contributing to Segmentation Project

Thanks for helping improve Segmentation Project.

## Local setup

Follow the README for dataset placement and install the model/XAI requirement files in a virtual environment. Do not commit datasets, `.npy` arrays, model weights, or private outputs.

## Tests

At minimum, run a syntax check:

```bash
python -m compileall -q preprocessing.py train_model.py explainability_report.py
```

For model changes, also report dataset version, training command, metrics, and generated report paths.

## Pull requests

- Fork the repository and create a focused branch.
- Keep changes small and explain the problem, change, and test result.
- Add or update tests when behaviour changes.
- Update the README when setup, behaviour, or limitations change.
- Never commit `.env` files, API keys, passwords, private data, or generated outputs.

## Issues

Include steps to reproduce, expected behaviour, actual behaviour, and relevant logs with secrets removed.
