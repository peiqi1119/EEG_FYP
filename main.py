"""Stable command-line entry point for the TactiSense research pipeline."""

from tactisense.ingestion.questionnaires import main


if __name__ == "__main__":
    raise SystemExit(main())
