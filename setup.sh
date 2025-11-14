#!/bin/bash

# Don't use set -e globally - we want to handle some errors gracefully

echo "=== 3D Gaussian Splat Auto Placement System Setup ==="

# Detect OS
OS="$(uname -s)"
echo "Detected OS: $OS"

# Create virtual environment
echo "Creating virtual environment..."
if ! python3 -m venv venv; then
    echo "Error: Failed to create virtual environment"
    exit 1
fi
source venv/bin/activate

# Upgrade pip
echo "Upgrading pip..."
if ! pip install --upgrade pip; then
    echo "Error: Failed to upgrade pip"
    exit 1
fi

# Install PyTorch (platform-specific)
echo "Installing PyTorch..."
if [[ "$OS" == "Darwin" ]]; then
    # macOS: Install PyTorch with MPS support (Metal Performance Shaders)
    echo "Installing PyTorch for macOS (MPS support)..."
    if ! pip install torch torchvision; then
        echo "Error: Failed to install PyTorch"
        exit 1
    fi
else
    # Linux/Windows: Install PyTorch with CUDA 11.8
    echo "Installing PyTorch with CUDA 11.8..."
    if ! pip install torch torchvision --index-url https://download.pytorch.org/whl/cu118; then
        echo "Error: Failed to install PyTorch"
        exit 1
    fi
fi

# Install other dependencies (try open3d separately if it fails)
echo "Installing dependencies..."
# Create temporary requirements file without open3d for Python 3.13 compatibility
grep -v "^#" requirements.txt | grep -v "open3d" > /tmp/requirements_no_open3d.txt || true

# Try to install all dependencies
set +e  # Temporarily disable exit on error
pip install -r requirements.txt
INSTALL_STATUS=$?
set -e  # Re-enable exit on error

if [ $INSTALL_STATUS -eq 0 ]; then
    echo "All dependencies installed successfully!"
else
    echo "Warning: Some dependencies failed to install. Trying to install without open3d first..."
    # Install all dependencies except open3d
    set +e
    pip install -r /tmp/requirements_no_open3d.txt
    set -e
    echo "Attempting to install open3d..."
    set +e
    pip install open3d>=0.17.0
    if [ $? -ne 0 ]; then
        echo "Warning: open3d installation failed. You may need Python 3.11 or 3.12 for open3d support. Continuing without it..."
    fi
    set -e
fi
rm -f /tmp/requirements_no_open3d.txt

# Download Grounding DINO
echo "Setting up Grounding DINO..."
mkdir -p models/groundingdino
if [ ! -d "models/groundingdino/GroundingDINO" ]; then
    cd models/groundingdino
    git clone https://github.com/IDEA-Research/GroundingDINO.git
    cd ../../
fi

# Install GroundingDINO (skip if it fails - the code can work with groundingdino-py package)
echo "Installing GroundingDINO from source..."
cd models/groundingdino/GroundingDINO

# The setup.py tries to install torch in an isolated build environment which fails
# We'll temporarily modify setup.py to skip the torch installation check since we already have torch
set +e  # Temporarily disable exit on error

# Create a backup and patch setup.py using Python to be more reliable
if [ -f "setup.py" ]; then
    cp setup.py setup.py.bak
    # Use Python to patch the setup.py file
    python3 << 'EOF'
import re

with open('setup.py', 'r') as f:
    content = f.read()

# Comment out the install_torch() call
content = re.sub(r'^install_torch\(\)', '# install_torch()  # Commented out - torch already installed', content, flags=re.MULTILINE)

with open('setup.py', 'w') as f:
    f.write(content)
EOF
fi

# Try installing with --no-build-isolation to use current environment
pip install -e . --no-build-isolation
INSTALL_GD_STATUS=$?

# Restore original setup.py if backup exists
if [ -f "setup.py.bak" ]; then
    mv setup.py.bak setup.py
fi

set -e  # Re-enable exit on error
cd ../../../
if [ $INSTALL_GD_STATUS -eq 0 ]; then
    echo "GroundingDINO installed successfully from source!"
    # Uninstall groundingdino-py to avoid dependency conflicts
    # The source installation provides the groundingdino package we need
    echo "Uninstalling groundingdino-py to avoid dependency conflicts..."
    pip uninstall -y groundingdino-py 2>/dev/null || true
else
    echo "Warning: Failed to install GroundingDINO from source."
    echo "The code may still work with the groundingdino-py package installed via pip."
    echo "If you encounter import errors, you may need to install GroundingDINO manually."
    echo "You can try: cd models/groundingdino/GroundingDINO && pip install -e . --no-build-isolation"
fi

# Download SAM checkpoint
echo "Downloading SAM checkpoint..."
mkdir -p models/sam
if [ ! -f "models/sam/sam_vit_h_4b8939.pth" ]; then
    if command -v curl &> /dev/null; then
        curl -L -o models/sam/sam_vit_h_4b8939.pth https://dl.fbaipublicfiles.com/segment_anything/sam_vit_h_4b8939.pth
    elif command -v wget &> /dev/null; then
        wget -P models/sam https://dl.fbaipublicfiles.com/segment_anything/sam_vit_h_4b8939.pth
    else
        echo "Error: Neither curl nor wget found. Please install one of them."
        exit 1
    fi
else
    echo "SAM checkpoint already downloaded, skipping..."
fi

# Download Grounding DINO checkpoint
echo "Downloading Grounding DINO checkpoint..."
if [ ! -f "models/groundingdino/groundingdino_swint_ogc.pth" ]; then
    if command -v curl &> /dev/null; then
        curl -L -o models/groundingdino/groundingdino_swint_ogc.pth https://github.com/IDEA-Research/GroundingDINO/releases/download/v0.1.0-alpha/groundingdino_swint_ogc.pth
    elif command -v wget &> /dev/null; then
        wget -P models/groundingdino https://github.com/IDEA-Research/GroundingDINO/releases/download/v0.1.0-alpha/groundingdino_swint_ogc.pth
    else
        echo "Error: Neither curl nor wget found. Please install one of them."
        exit 1
    fi
else
    echo "Grounding DINO checkpoint already downloaded, skipping..."
fi

echo "=== Setup Complete ==="
echo "Activate the environment with: source venv/bin/activate"
