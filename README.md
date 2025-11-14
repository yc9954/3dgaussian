# 3D Gaussian Splat Auto Placement System

Inference-only pipeline for automatically placing 3D objects into Gaussian Splat scenes without training.

## Features

- **Load Gaussian Splats**: Support for `.ply`, `.splat`, and `.luma` formats
- **Object Detection**: Multi-view object detection using Grounding DINO + SAM
- **Empty Space Detection**: Automatic identification of empty spaces using 3D occupancy grids
- **Auto Placement**: Intelligent 3D object placement with collision detection
- **Scene Merging**: Combine background splats with placed objects
- **Export**: Save merged scenes as `.ply` files

## System Architecture

```
3dgaussian/
├── src/
│   ├── loaders/           # Gaussian Splat file loaders
│   │   └── splat_loader.py
│   ├── detection/         # Object detection (Grounding DINO + SAM)
│   │   └── object_detector.py
│   ├── placement/         # Object placement logic
│   │   ├── occupancy_grid.py
│   │   └── object_placer.py
│   ├── export/            # Scene merging and export
│   │   └── scene_merger.py
│   └── utils/             # Rendering utilities
│       └── renderer.py
├── models/                # Model checkpoints
├── examples/              # Example data
├── configs/               # Configuration files
├── main.py               # CLI interface
├── requirements.txt      # Python dependencies
└── setup.sh             # Setup script
```

## Installation

### Prerequisites

- Python 3.8+
- CUDA 11.8+ (for GPU support)
- 8GB+ GPU memory recommended

### Setup

```bash
# Clone repository
git clone https://github.com/yourusername/3dgaussian.git
cd 3dgaussian

# Run setup script
chmod +x setup.sh
./setup.sh

# Activate virtual environment
source venv/bin/activate
```

### Manual Installation

```bash
# Create virtual environment
python3 -m venv venv
source venv/bin/activate

# Install dependencies
pip install -r requirements.txt

# Download model checkpoints
mkdir -p models/sam models/groundingdino

# SAM checkpoint
wget -P models/sam https://dl.fbaipublicfiles.com/segment_anything/sam_vit_h_4b8939.pth

# Grounding DINO checkpoint
wget -P models/groundingdino https://github.com/IDEA-Research/GroundingDINO/releases/download/v0.1.0-alpha/groundingdino_swint_ogc.pth
```

## Usage

### Basic Usage

Place a 3D object into a Gaussian Splat scene:

```bash
python main.py \
  --splat scene.ply \
  --object chair.glb \
  --output merged_scene.ply
```

### Advanced Options

#### Object Detection

Detect objects in the scene across multiple views:

```bash
python main.py \
  --splat scene.ply \
  --output result.ply \
  --mode detect \
  --num-views 16 \
  --detection-prompt "chair . table . furniture" \
  --save-views
```

#### Custom Placement

Place object with custom settings:

```bash
python main.py \
  --splat scene.ply \
  --object furniture.obj \
  --output merged.ply \
  --object-scale 1.5 \
  --place-on-floor \
  --grid-resolution 0.05 \
  --num-candidates 10
```

#### Find Empty Spaces

Analyze empty spaces without placing objects:

```bash
python main.py \
  --splat scene.ply \
  --output analysis.ply \
  --grid-resolution 0.1 \
  --min-empty-volume 0.1
```

### Command Line Arguments

#### Required
- `--splat`: Input Gaussian Splat file (`.ply`, `.splat`, `.luma`)
- `--output`: Output file path (`.ply`)

#### Object Placement
- `--object`: 3D object file to place (`.glb`, `.obj`, `.ply`)
- `--object-scale`: Target object size in meters (default: 1.0)
- `--object-density`: Points per cubic meter (default: 1000)
- `--place-on-floor`: Place object on floor level
- `--num-candidates`: Number of placement candidates (default: 5)

#### Object Detection
- `--detect`: Enable object detection
- `--detection-prompt`: Text prompt for detection
- `--num-views`: Number of camera views (default: 8)
- `--save-views`: Save rendered views to disk

#### Occupancy Grid
- `--grid-resolution`: Grid cell size in meters (default: 0.1)
- `--dilation-factor`: Dilation factor for occupied regions (default: 1.5)
- `--min-empty-volume`: Minimum empty region volume in m³ (default: 0.01)

#### Other
- `--device`: Device to use (`cuda` or `cpu`)
- `--mode`: Operation mode (`full`, `detect`, `place`, `merge`)
- `--output-dir`: Directory for intermediate results (default: `output`)

## Examples

### Example 1: Simple Object Placement

```bash
python main.py \
  --splat examples/room.ply \
  --object examples/chair.glb \
  --output output/room_with_chair.ply \
  --place-on-floor
```

### Example 2: Multiple Objects

```bash
# Place first object
python main.py \
  --splat scene.ply \
  --object chair.glb \
  --output scene_with_chair.ply

# Place second object
python main.py \
  --splat scene_with_chair.ply \
  --object table.obj \
  --output scene_final.ply
```

### Example 3: Detection + Placement

```bash
python main.py \
  --splat scene.ply \
  --detect \
  --object chair.glb \
  --output result.ply \
  --num-views 12 \
  --save-views \
  --place-on-floor
```

## Python API

### Load Gaussian Splat

```python
from src.loaders.splat_loader import SplatLoader

# Load splat
splat = SplatLoader.load("scene.ply")

# Get info
print(f"Points: {len(splat)}")
print(f"Bounds: {splat.get_bounds()}")

# Convert to point cloud
pcd = splat.to_point_cloud()
```

### Place Object

```python
from src.loaders.splat_loader import SplatLoader
from src.placement.occupancy_grid import OccupancyGrid
from src.placement.object_placer import ObjectLoader, ObjectPlacer

# Load scene
splat = SplatLoader.load("scene.ply")

# Create occupancy grid
bounds = splat.get_bounds()
grid = OccupancyGrid(bounds, resolution=0.1)
grid.mark_occupied_from_splat(splat)

# Load and place object
obj = ObjectLoader.load("chair.glb")
placer = ObjectPlacer(grid)
placed_obj, info = placer.auto_place_object(obj, target_size=1.0)

# Convert to splat
object_splat = placer.object_to_splat(placed_obj)
```

### Merge and Export

```python
from src.export.scene_merger import SceneComposer
from src.loaders.splat_loader import save_splat_ply

# Compose scene
composer = SceneComposer(background_splat)
composer.add_object(object_splat, metadata={'label': 'chair'})

# Export
merged = composer.compose()
save_splat_ply(merged, "output.ply")
```

## Technical Details

### Gaussian Splat Format

The system supports standard Gaussian Splat `.ply` files with:
- `x, y, z`: Positions
- `red, green, blue` or `f_dc_*`: Colors / SH coefficients
- `opacity`: Transparency
- `scale_*`: Scale parameters
- `rot_*`: Rotation quaternions

### Occupancy Grid

- 3D voxel grid for spatial reasoning
- Configurable resolution (default: 0.1m)
- Binary occupancy with dilation
- Connected component analysis for empty regions

### Object Detection

- Grounding DINO: Open-vocabulary object detection
- SAM: Instance segmentation
- Multi-view aggregation for 3D consistency
- Fallback methods if models unavailable

### Placement Algorithm

1. Parse Gaussian Splat scene
2. Build occupancy grid
3. Find empty regions via connected components
4. Score candidates by volume, height, and constraints
5. Place object with collision checking
6. Convert object to Gaussian representation
7. Merge with background scene

## Limitations

- No model training (inference-only)
- Simplified object-to-splat conversion
- Basic visibility testing
- No physics simulation

## Troubleshooting

### CUDA Out of Memory

Reduce image resolution or number of views:
```bash
python main.py --splat scene.ply --object chair.glb --output result.ply --num-views 4
```

### No Empty Spaces Found

Try lower grid resolution or smaller dilation:
```bash
python main.py --splat scene.ply --object chair.glb --output result.ply \
  --grid-resolution 0.15 --dilation-factor 1.0
```

### Model Loading Errors

The system includes fallback methods. For full functionality:
1. Check model checkpoints are downloaded
2. Verify CUDA is available
3. Check GPU memory

## References

- [Gaussian Splatting](https://github.com/graphdeco-inria/gaussian-splatting)
- [gsplat](https://github.com/nerfstudio-project/gsplat)
- [Grounding DINO](https://github.com/IDEA-Research/GroundingDINO)
- [Segment Anything](https://github.com/facebookresearch/segment-anything)
- [Nerfstudio](https://github.com/nerfstudio-project/nerfstudio)

## License

MIT License

## Contributing

Contributions welcome! Please open issues or pull requests.
