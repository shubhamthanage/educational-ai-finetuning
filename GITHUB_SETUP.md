# 🚀 GitHub Setup Guide

This guide will help you push your Educational AI Fine-tuning Pipeline to GitHub.

## 📋 Prerequisites

1. **GitHub Account**: Make sure you have a GitHub account
2. **Git Installed**: Verify Git is installed on your system
3. **SSH Key**: Set up SSH keys for GitHub (recommended) or use HTTPS

## 🔑 Step 1: Create GitHub Repository

1. Go to [GitHub.com](https://github.com) and sign in
2. Click the "+" icon in the top right corner
3. Select "New repository"
4. Fill in the repository details:
   - **Repository name**: `educational-ai-finetuning` (or your preferred name)
   - **Description**: `End-to-end pipeline for fine-tuning LLMs on educational content with macOS support`
   - **Visibility**: Choose Public or Private
   - **Initialize**: Don't initialize with README (we already have one)
5. Click "Create repository"

## 🔗 Step 2: Connect Local Repository to GitHub

After creating the repository, GitHub will show you commands. Use these:

### Option A: SSH (Recommended)
```bash
# Add the remote repository
git remote add origin git@github.com:YOUR_USERNAME/educational-ai-finetuning.git

# Push to GitHub
git branch -M main
git push -u origin main
```

### Option B: HTTPS
```bash
# Add the remote repository
git remote add origin https://github.com/YOUR_USERNAME/educational-ai-finetuning.git

# Push to GitHub
git branch -M main
git push -u origin main
```

## 📝 Step 3: Update README with Your Repository URL

Edit the README.md file and replace `<repository-url>` with your actual GitHub URL:

```bash
# Find and replace in README.md
sed -i 's/<repository-url>/https:\/\/github.com\/YOUR_USERNAME\/educational-ai-finetuning.git/g' README.md
```

## 🏷️ Step 4: Create Release Tags (Optional)

Create version tags for your releases:

```bash
# Create and push a version tag
git tag -a v1.0.0 -m "Initial release with macOS support"
git push origin v1.0.0
```

## 🔧 Step 5: Configure GitHub Repository Settings

1. **Enable Issues**: Go to Settings → General → Features → Issues
2. **Enable Discussions**: Go to Settings → General → Features → Discussions
3. **Add Topics**: Go to the repository page → click the gear icon → add topics like:
   - `ai`
   - `machine-learning`
   - `fine-tuning`
   - `educational`
   - `streamlit`
   - `macos`
   - `llm`
   - `lora`

## 📊 Step 6: Add Repository Badges (Optional)

Add these badges to your README.md at the top:

```markdown
![Python](https://img.shields.io/badge/python-3.10+-blue.svg)
![PyTorch](https://img.shields.io/badge/PyTorch-2.0+-red.svg)
![Streamlit](https://img.shields.io/badge/Streamlit-1.28+-green.svg)
![macOS](https://img.shields.io/badge/macOS-Compatible-lightgrey.svg)
![License](https://img.shields.io/badge/License-MIT-yellow.svg)
```

## 🚀 Step 7: Set Up GitHub Actions (Optional)

Create `.github/workflows/ci.yml` for automated testing:

```yaml
name: CI

on: [push, pull_request]

jobs:
  test:
    runs-on: ubuntu-latest
    
    steps:
    - uses: actions/checkout@v3
    
    - name: Set up Python
      uses: actions/setup-python@v4
      with:
        python-version: '3.10'
    
    - name: Install dependencies
      run: |
        python -m pip install --upgrade pip
        pip install -r requirements_simple.txt
    
    - name: Test imports
      run: |
        python -c "import torch, transformers, streamlit; print('All imports successful')"
```

## 📚 Step 8: Create Additional Documentation

Consider creating these additional files:

1. **CONTRIBUTING.md**: Guidelines for contributors
2. **LICENSE**: MIT License file
3. **CHANGELOG.md**: Track changes and versions
4. **docs/**: Folder with detailed documentation

## 🎯 Step 9: Verify Your Setup

1. Visit your repository on GitHub
2. Check that all files are present
3. Verify the README displays correctly
4. Test the clone command:
   ```bash
   git clone https://github.com/YOUR_USERNAME/educational-ai-finetuning.git
   ```

## 🔄 Step 10: Future Updates

For future updates:

```bash
# Make your changes
git add .
git commit -m "Your commit message"
git push origin main
```

## 🆘 Troubleshooting

### SSH Key Issues
```bash
# Test SSH connection
ssh -T git@github.com

# If issues, regenerate SSH key
ssh-keygen -t ed25519 -C "your_email@example.com"
# Then add to GitHub: Settings → SSH and GPG keys
```

### Large File Issues
```bash
# If you have large model files, use Git LFS
git lfs install
git lfs track "*.bin"
git lfs track "*.safetensors"
git add .gitattributes
git commit -m "Add LFS tracking"
```

### Permission Issues
```bash
# Make sure you have write access to the repository
# Check your GitHub permissions
```

## 🎉 Success!

Once everything is set up, your repository will be available at:
`https://github.com/YOUR_USERNAME/educational-ai-finetuning`

Share it with the community and start collaborating! 🌟
