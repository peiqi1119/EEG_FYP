# EEG FYP

An EEG processing and analysis project for the final-year project (FYP).

## Repository status

This repository is being prepared for development. The current `main.py` is an
empty entry point, and the analysis pipeline has not yet been added to version
control.

## Project layout

```text
.
├── main.py          # Main entry point
├── preprocessing/   # EEG preprocessing code and notes
├── features/        # Feature extraction code and notes
├── data/            # Local recordings/questionnaires (not committed)
├── processed_eeg/   # Local processed data (not committed)
└── results/         # Local generated outputs (not committed)
```

## Privacy and data handling

Raw EEG recordings and questionnaire documents are intentionally excluded from
Git with `.gitignore`. Do not commit participant-identifying information or
research data to a public repository. Store approved datasets separately and
document how collaborators can obtain them through the appropriate controlled
channel.

## Local setup

1. Create and activate a Python virtual environment.
2. Install the project dependencies once they are documented in a dependency
   file such as `requirements.txt` or `pyproject.toml`.
3. Run the project entry point with:

   ```bash
   python main.py
   ```

## Development

Commit source code, documentation, configuration templates, and tests. Keep
local environments, raw data, processed data, and generated results out of
version control.
