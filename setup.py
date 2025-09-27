#!/usr/bin/env python3
"""
Setup script for Educational AI Fine-tuning Pipeline
"""

from setuptools import setup, find_packages
import os

# Read README for long description
with open("README.md", "r", encoding="utf-8") as fh:
    long_description = fh.read()

# Read requirements
with open("requirements.txt", "r", encoding="utf-8") as fh:
    requirements = [line.strip() for line in fh if line.strip() and not line.startswith("#")]

setup(
    name="educational-ai-finetuning",
    version="1.0.0",
    author="Educational AI Team",
    author_email="team@educational-ai.com",
    description="End-to-end pipeline for fine-tuning LLMs on educational content",
    long_description=long_description,
    long_description_content_type="text/markdown",
    url="https://github.com/educational-ai/finetuning-pipeline",
    packages=find_packages(),
    classifiers=[
        "Development Status :: 4 - Beta",
        "Intended Audience :: Education",
        "Intended Audience :: Developers",
        "Intended Audience :: Science/Research",
        "License :: OSI Approved :: MIT License",
        "Operating System :: OS Independent",
        "Programming Language :: Python :: 3",
        "Programming Language :: Python :: 3.10",
        "Programming Language :: Python :: 3.11",
        "Topic :: Scientific/Engineering :: Artificial Intelligence",
        "Topic :: Education",
        "Topic :: Software Development :: Libraries :: Python Modules",
    ],
    python_requires=">=3.10",
    install_requires=requirements,
    extras_require={
        "dev": [
            "pytest>=7.0.0",
            "black>=23.0.0",
            "flake8>=6.0.0",
            "mypy>=1.0.0",
            "pre-commit>=3.0.0",
        ],
        "distributed": [
            "deepspeed>=0.12.0",
            "accelerate>=0.24.0",
        ],
        "evaluation": [
            "rouge-score>=0.1.2",
            "bert-score>=0.3.13",
            "sentence-transformers>=2.2.0",
        ],
    },
    entry_points={
        "console_scripts": [
            "educational-ai-demo=run_demo:main",
            "educational-ai-train=src.trainer:main",
            "educational-ai-process=src.data_processor:main",
            "educational-ai-evaluate=src.evaluator:main",
            "educational-ai-h100=src.h100_pipeline:main",
        ],
    },
    include_package_data=True,
    package_data={
        "": ["*.yaml", "*.json", "*.md"],
    },
    project_urls={
        "Bug Reports": "https://github.com/educational-ai/finetuning-pipeline/issues",
        "Source": "https://github.com/educational-ai/finetuning-pipeline",
        "Documentation": "https://educational-ai.github.io/finetuning-pipeline/",
    },
)
