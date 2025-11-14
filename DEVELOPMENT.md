# Development Guide

## Architecture Overview

This project implements an inference-only pipeline for placing 3D objects into Gaussian Splat scenes.

### Core Components

1. **Loaders** (`src/loaders/`)
   - Parse and load Gaussian Splat files
   - Support multiple formats (.ply, .splat, .luma)
   - Convert between representations

2. **Detection** (`src/detection/`)
   - Grounding DINO for object detection
   - SAM for instance segmentation
   - Multi-view aggregation

3. **Placement** (`src/placement/`)
   - 3D occupancy grid construction
   - Empty space detection
   - Collision-free placement
   - Object-to-splat conversion

4. **Export** (`src/export/`)
   - Scene composition
   - Splat merging
   - File export

5. **Utils** (`src/utils/`)
   - Multi-view rendering
   - Visualization helpers

## Development Setup

```bash
# Install in development mode
pip install -e .

# Install dev dependencies
pip install pytest black flake8 mypy
```

## Code Style

- **Python**: PEP 8
- **Formatting**: Black
- **Linting**: Flake8
- **Type Hints**: mypy

```bash
# Format code
black src/ main.py

# Lint
flake8 src/ main.py

# Type check
mypy src/ main.py
```

## Testing

```bash
# Run all tests
pytest tests/

# Run specific test
pytest tests/test_splat_loader.py

# With coverage
pytest --cov=src tests/
```

## Adding New Features

### Adding a New File Format

1. Add loader in `src/loaders/splat_loader.py`:

```python
@staticmethod
def _load_custom_format(file_path):
    """Load from custom format"""
    # Implementation
    pass
```

2. Register in `SplatLoader.load()`:

```python
elif ext == '.custom':
    return SplatLoader._load_custom_format(file_path)
```

### Adding a New Detection Model

1. Create detector class in `src/detection/`:

```python
class CustomDetector:
    def detect_objects(self, image, prompt):
        # Implementation
        pass
```

2. Use same interface as `ObjectDetector`

### Custom Placement Strategy

1. Subclass `EmptySpaceFinder`:

```python
class CustomFinder(EmptySpaceFinder):
    def _compute_placement_score(self, position, region, object_size, constraints):
        # Custom scoring logic
        pass
```

## Optimization Tips

### Memory Optimization

- Use `float32` instead of `float64`
- Process in batches for large scenes
- Clear GPU cache between operations

```python
import torch
torch.cuda.empty_cache()
```

### Speed Optimization

- Lower grid resolution for faster processing
- Reduce number of rendering views
- Use CPU for small scenes
- Parallelize multi-object placement

### Quality Optimization

- Higher grid resolution (0.05m)
- More rendering views (16+)
- Fine-tune dilation factors
- Manual placement refinement

## Debugging

### Enable Verbose Logging

```python
import logging
logging.basicConfig(level=logging.DEBUG)
```

### Visualize Occupancy Grid

```python
from src.placement.occupancy_grid import OccupancyGrid

grid = OccupancyGrid(bounds, resolution=0.1)
grid.mark_occupied_from_splat(splat)

# Visualize
pcd = grid.visualize()
import open3d as o3d
o3d.visualization.draw_geometries([pcd])
```

### Debug Placement Candidates

```python
candidates = finder.find_placement_positions(object_size, n_positions=10)

for i, c in enumerate(candidates):
    print(f"Candidate {i}: pos={c['position']}, score={c['score']:.2f}")
```

## Performance Benchmarks

### Typical Performance (RTX 3090)

- Load 100K splat: ~1s
- Build occupancy grid: ~2s
- Render 8 views: ~5s
- Object detection: ~3s per view
- Find empty spaces: ~1s
- Place object: <1s
- Merge scenes: ~1s

**Total**: ~15-20s for full pipeline

### Optimization Strategies

1. **Precompute**: Cache occupancy grids
2. **Parallelize**: Multi-view rendering
3. **Reduce**: Lower resolution/views
4. **GPU**: Use CUDA for all operations

## API Reference

### SplatLoader

```python
from src.loaders.splat_loader import SplatLoader, save_splat_ply

# Load
splat = SplatLoader.load("scene.ply")

# Access data
splat.xyz          # [N, 3] positions
splat.rgb          # [N, 3] colors
splat.opacity      # [N] opacity
splat.scale        # [N, 3] scale
splat.rotation     # [N, 4] quaternion

# Methods
splat.to_point_cloud()  # Convert to Open3D
splat.get_bounds()      # Get bounding box
len(splat)              # Number of splats

# Save
save_splat_ply(splat, "output.ply")
```

### OccupancyGrid

```python
from src.placement.occupancy_grid import OccupancyGrid

# Create
grid = OccupancyGrid(bounds, resolution=0.1)

# Mark occupied
grid.mark_occupied(points)  # Numpy array [N, 3]
grid.mark_occupied_from_splat(splat)

# Query
grid.is_collision_free(position, object_size)
regions = grid.find_empty_regions(min_volume=0.1)

# Visualize
pcd = grid.visualize()
```

### ObjectPlacer

```python
from src.placement.object_placer import ObjectLoader, ObjectPlacer

# Load object
obj = ObjectLoader.load("chair.glb")

# Create placer
placer = ObjectPlacer(occupancy_grid)

# Auto-place
placed_obj, info = placer.auto_place_object(
    obj,
    target_size=1.0,
    n_candidates=5,
    constraints={'min_height': 0.0}
)

# Manual place
placer.place_object(obj, position=[1, 2, 0.5], on_floor=True)

# Convert to splat
splat = placer.object_to_splat(obj, density=1000)
```

### SceneComposer

```python
from src.export.scene_merger import SceneComposer

# Create composer
composer = SceneComposer(background_splat)

# Add objects
composer.add_object(object_splat1, metadata={'label': 'chair'})
composer.add_object(object_splat2, metadata={'label': 'table'})

# Compose and export
merged = composer.compose()
composer.export("output.ply")
```

## Common Issues

### Issue: Import Errors

```python
# Add to PYTHONPATH
import sys
sys.path.insert(0, '/path/to/3dgaussian')
```

### Issue: CUDA Errors

```python
# Check CUDA availability
import torch
print(torch.cuda.is_available())
print(torch.cuda.get_device_name(0))

# Force CPU
device = 'cpu'
```

### Issue: Memory Leaks

```python
# Clear cache
import gc
gc.collect()

import torch
torch.cuda.empty_cache()
```

## Contributing

1. Fork the repository
2. Create a feature branch
3. Write tests for new features
4. Ensure all tests pass
5. Submit pull request

### Commit Message Format

```
type(scope): subject

body

footer
```

Types: `feat`, `fix`, `docs`, `style`, `refactor`, `test`, `chore`

Example:
```
feat(placement): add custom placement constraints

- Add support for user-defined scoring functions
- Allow multiple constraint types
- Update documentation

Closes #123
```

## Release Process

1. Update version in `setup.py`
2. Update CHANGELOG.md
3. Create git tag
4. Build and upload to PyPI

```bash
python setup.py sdist bdist_wheel
twine upload dist/*
```

## Resources

- **Documentation**: See README.md, QUICKSTART.md
- **Examples**: See examples/ directory
- **Tests**: See tests/ directory
- **Issues**: GitHub Issues
- **Discussions**: GitHub Discussions
