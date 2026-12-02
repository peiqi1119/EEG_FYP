"""Resolve project resources independently of module location or working directory."""

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
