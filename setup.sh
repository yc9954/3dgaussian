#!/bin/bash

echo "=== 3D Gaussian Splat Auto Placement System Setup ==="

# Create virtual environment
echo "Creating virtual environment..."
python3 -m venv venv
source venv/bin/activate

# Upgrade pip
echo "Upgrading pip..."
pip install --upgrade pip

# Install PyTorch (CUDA 11.8)
echo "Installing PyTorch..."
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu118

# Install other dependencies
echo "Installing dependencies..."
pip install -r requirements.txt

# Download Grounding DINO
echo "Setting up Grounding DINO..."
mkdir -p models/groundingdino
cd models/groundingdino
git clone https://github.com/IDEA-Research/GroundingDINO.git
cd GroundingDINO
pip install -e .
cd ../../../

# Download SAM checkpoint
echo "Downloading SAM checkpoint..."
mkdir -p models/sam
wget -P models/sam https://dl.fbaipublicfiles.com/segment_anything/sam_vit_h_4b8939.pth

# Download Grounding DINO checkpoint
echo "Downloading Grounding DINO checkpoint..."
wget -P models/groundingdino https://github.com/IDEA-Research/GroundingDINO/releases/download/v0.1.0-alpha/groundingdino_swint_ogc.pth

echo "=== Setup Complete ==="
echo "Activate the environment with: source venv/bin/activate"
