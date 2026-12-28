"""Fixed-weight stories260K on the KV260: model, quantisation, analysis and RTL generation."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
MODEL_DIR = ROOT / "model"
BUILD_DIR = ROOT / "build"
RESULTS_DIR = ROOT / "results"
