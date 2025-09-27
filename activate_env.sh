#!/bin/bash
# Activation script for the fine-tuning project virtual environment

echo "Activating virtual environment for fine-tuning project..."
source venv/bin/activate

echo "Virtual environment activated!"
echo "Python version: $(python --version)"
echo "Pip version: $(pip --version)"
echo ""
echo "To deactivate, run: deactivate"
echo "To run the project, you can use:"
echo "  - python run_demo_macos.py (macOS compatible)"
echo "  - python run_demo.py --mode demo-only"
echo "  - streamlit run src/demo_app_simple.py"
echo "  - streamlit run src/demo_app_macos.py"
echo "  - python src/finetune_qlora.py"
echo ""
echo "Note: The main demo uses unsloth which requires NVIDIA/Intel GPU."
echo "Use the macOS versions for Apple Silicon compatibility."
echo ""
