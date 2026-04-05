#!/bin/bash
# setup.sh — Bootstrap the fraud detection project environment.
# Creates a virtual environment and installs all required dependencies.

set -e  # Exit immediately if any command fails

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
VENV_DIR="$PROJECT_ROOT/venv"
REQUIREMENTS="$PROJECT_ROOT/requirements.txt"

echo "============================================"
echo "  Fraud Detection — Environment Setup"
echo "============================================"
echo ""

# ── Step 1: Create virtual environment if it doesn't exist ────────────────────
if [ ! -d "$VENV_DIR" ]; then
    echo "[1/3] Creating virtual environment at $VENV_DIR ..."
    python3 -m venv "$VENV_DIR"
    echo "      Virtual environment created."
else
    echo "[1/3] Virtual environment already exists — skipping creation."
fi

# ── Step 2: Activate the virtual environment ──────────────────────────────────
echo "[2/3] Activating virtual environment ..."
source "$VENV_DIR/bin/activate"
echo "      Active Python: $(which python)"
echo "      Python version: $(python --version)"

# ── Step 3: Install dependencies ──────────────────────────────────────────────
echo "[3/3] Installing dependencies from requirements.txt ..."
pip install --upgrade pip --quiet
pip install -r "$REQUIREMENTS"

echo ""
echo "============================================"
echo "  Setup complete!"
echo "  To activate the environment manually:"
echo "  source venv/bin/activate"
echo "============================================"
