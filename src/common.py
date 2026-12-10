"""Shared paths and constants."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
INTERIM = ROOT / "data" / "interim"
OUT = ROOT / "outputs"
TABLES = OUT / "tables"
FIGS = OUT / "figures"
for p in (INTERIM, TABLES, FIGS):
    p.mkdir(parents=True, exist_ok=True)

SEED = 42
ILLEGAL = ("wide", "Overstep", "other")  # deliveries that do not use up a ball
