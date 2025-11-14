# Quick Start Guide

Get started with 3D Gaussian Splat Auto Placement in 5 minutes.

## Prerequisites

- Python 3.8+
- CUDA-capable GPU (recommended)
- 8GB+ GPU memory

## Installation

### 1. Clone and Setup

```bash
git clone https://github.com/yourusername/3dgaussian.git
cd 3dgaussian
chmod +x setup.sh
./setup.sh
source venv/bin/activate
```

### 2. Download Example Data

```bash
# Create examples directory
mkdir -p examples

# Download example Gaussian Splat (example - replace with actual URL)
# You can use your own .ply file from Luma AI or other sources
wget -O examples/scene.ply https://example.com/scene.ply

# Download example 3D object
wget -O examples/chair.glb https://example.com/chair.glb
```

## Basic Usage

### Example 1: Place a Single Object

```bash
python main.py \
  --splat examples/scene.ply \
  --object examples/chair.glb \
  --output output/scene_with_chair.ply \
  --place-on-floor
```

**What this does:**
1. Loads the Gaussian Splat scene
2. Analyzes the scene to find empty spaces
3. Automatically places the chair in an optimal location
4. Exports the merged scene

### Example 2: Analyze Empty Spaces

```bash
python main.py \
  --splat examples/scene.ply \
  --output output/analysis.ply \
  --grid-resolution 0.1
```

**Output:**
- Shows available empty regions
- Reports positions and volumes
- Helps you understand scene layout

### Example 3: Custom Object Size

```bash
python main.py \
  --splat examples/scene.ply \
  --object examples/table.obj \
  --output output/scene_with_table.ply \
  --object-scale 1.5 \
  --place-on-floor
```

**Parameters:**
- `--object-scale 1.5`: Makes object 1.5 meters in max dimension
- `--place-on-floor`: Ensures object sits on floor level

## Python API Quick Start

### Load and Explore

```python
from src.loaders.splat_loader import SplatLoader

# Load Gaussian Splat
splat = SplatLoader.load("examples/scene.ply")

# Get information
print(f"Number of points: {len(splat)}")
print(f"Bounds: {splat.get_bounds()}")

# Convert to Open3D point cloud for visualization
pcd = splat.to_point_cloud()
```

### Place an Object

```python
from src.loaders.splat_loader import SplatLoader
from src.placement.occupancy_grid import OccupancyGrid
from src.placement.object_placer import ObjectLoader, ObjectPlacer
from src.export.scene_merger import SceneComposer

# 1. Load scene
splat = SplatLoader.load("examples/scene.ply")

# 2. Create occupancy grid
bounds = splat.get_bounds()
grid = OccupancyGrid(bounds, resolution=0.1)
grid.mark_occupied_from_splat(splat)

# 3. Load and place object
obj = ObjectLoader.load("examples/chair.glb")
placer = ObjectPlacer(grid)
placed_obj, info = placer.auto_place_object(obj, target_size=1.0)

# 4. Convert to Gaussian Splat
object_splat = placer.object_to_splat(placed_obj)

# 5. Merge and export
composer = SceneComposer(splat)
composer.add_object(object_splat, metadata={'label': 'chair'})
composer.export("output/result.ply")
```

## Common Parameters

### Grid Resolution
- **--grid-resolution 0.1**: 10cm cells (default, balanced)
- **--grid-resolution 0.05**: 5cm cells (fine, slower)
- **--grid-resolution 0.2**: 20cm cells (coarse, faster)

### Object Scale
- **--object-scale 1.0**: 1 meter max dimension
- **--object-scale 0.5**: 50cm max dimension
- Use actual measurements for realistic sizes

### Placement Options
- **--place-on-floor**: Force floor placement
- **--num-candidates 10**: Evaluate 10 positions (default: 5)
- **--dilation-factor 1.5**: Safety margin around objects

## Expected Output

```
=== Loading Gaussian Splat ===
Input: examples/scene.ply
Loaded 100000 Gaussian splats
Bounds: [-2.5 -2.5  0.0] to [2.5 2.5 3.0]

=== Finding Empty Spaces ===
Created occupancy grid: [50 50 30] @ 0.1m resolution
Marked 45000 occupied cells
Found 8 empty regions
  Region 1: center=[1.2 -0.5 0.3], volume=0.850 m³
  Region 2: center=[-1.0 1.2 0.3], volume=0.620 m³

=== Placing 3D Asset ===
Object: examples/chair.glb
Loaded mesh: 8532 vertices, 16842 faces
Object size: [0.5 0.5 0.9]
Normalized object: scale=2.000, new_size=[1.0 1.0 1.8]
Placed object at [1.2 -0.5 0.3]
Placement score: 8.45
Converted object to splat: 5000 points

=== Exporting Scene ===
Output: output/scene_with_chair.ply
Merging 2 splats...
Added splat 'background' with 100000 points
Added splat 'object_0' with 5000 points
Merged scene: 105000 total points
Saved 105000 Gaussian splats to output/scene_with_chair.ply
Scene exported successfully!

=== Complete ===
```

## Visualization

### View with Open3D

```python
import open3d as o3d
from src.loaders.splat_loader import SplatLoader

splat = SplatLoader.load("output/scene_with_chair.ply")
pcd = splat.to_point_cloud()
o3d.visualization.draw_geometries([pcd])
```

### View with Gaussian Splat Viewer

Export the .ply file and use any Gaussian Splat viewer:
- [antimatter15.com/splat](https://antimatter15.com/splat/)
- [playcanvas Supersplat](https://playcanvas.com/supersplat)
- [Luma AI Viewer](https://lumalabs.ai/)

## Troubleshooting

### Issue: "No empty spaces found"

**Solution:** Reduce dilation or increase grid resolution
```bash
python main.py --splat scene.ply --object chair.glb --output result.ply \
  --dilation-factor 1.0 --grid-resolution 0.15
```

### Issue: "CUDA out of memory"

**Solution:** Use CPU or reduce views
```bash
python main.py --splat scene.ply --object chair.glb --output result.ply \
  --device cpu
```

Or reduce rendering:
```bash
python main.py --splat scene.ply --object chair.glb --output result.ply \
  --num-views 4
```

### Issue: "Object too large/small"

**Solution:** Adjust object scale
```bash
python main.py --splat scene.ply --object chair.glb --output result.ply \
  --object-scale 0.8
```

## Next Steps

1. **Read the full documentation**: See [README.md](README.md)
2. **Try examples**: Check [examples/example_usage.py](examples/example_usage.py)
3. **Customize placement**: Modify constraints and scoring
4. **Add object detection**: Use `--detect` flag with Grounding DINO
5. **Place multiple objects**: Run sequentially or in batch

## Getting Gaussian Splat Files

### From Luma AI
1. Capture scene with Luma AI app
2. Export as "Gaussian Splat" or "PLY"
3. Download .ply or .luma file

### From Nerfstudio
```bash
ns-export gaussian-splat --load-config config.yml --output-dir exports/
```

### From Other Sources
- Any 3D Gaussian Splatting training pipeline
- Must export to standard .ply format
- Should include position, color, and splat parameters

## Tips for Best Results

1. **Scene Quality**: Higher quality input splats = better results
2. **Object Size**: Match real-world dimensions for realistic placement
3. **Grid Resolution**: Balance between accuracy and speed
4. **Floor Placement**: Use `--place-on-floor` for furniture
5. **Multiple Objects**: Update occupancy grid between placements

## Support

- **Issues**: https://github.com/yourusername/3dgaussian/issues
- **Documentation**: See README.md and PROJECT_STRUCTURE.md
- **Examples**: See examples/ directory
