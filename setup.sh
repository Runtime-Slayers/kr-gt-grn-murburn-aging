#!/bin/bash
# System and Python environment installation script for KR-GT V18 Pipeline

echo "========================================================================"
echo "Initializing environment setup for KR-GT V18 project..."
echo "========================================================================"

# Check if Python is installed
if ! command -v python &> /dev/null
then
    echo "❌ Python is not installed. Please install Python 3.9+ to continue."
    exit 1
fi

echo "✓ Python installation found."

# Create virtual environment if it does not exist
if [ ! -d ".venv" ]; then
    echo "Creating virtual environment .venv..."
    python -m venv .venv
fi

# Activate virtual environment based on OS type
echo "Activating virtual environment..."
if [[ "$OSTYPE" == "msys" || "$OSTYPE" == "cygwin" || "$OSTYPE" == "win32" ]]; then
    source .venv/Scripts/activate
else
    source .venv/bin/activate
fi

# Upgrade pip
echo "Upgrading pip..."
pip install --upgrade pip

# Install dependencies
echo "Installing python packages from requirements.txt..."
pip install -r requirements.txt

echo "========================================================================"
echo "✓ Environment setup successfully completed!"
echo "👉 To activate virtual environment, run: source .venv/bin/activate"
echo "👉 To run the pipeline, run: python main.py --all"
echo "========================================================================"
