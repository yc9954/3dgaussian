# Project Structure

```
3dgaussian/
│
├── main.py                      # Main CLI interface
├── setup.sh                     # Setup script
├── requirements.txt             # Python dependencies
├── README.md                    # Project documentation
├── LICENSE                      # MIT License
├── PROJECT_STRUCTURE.md         # This file
├── .gitignore                   # Git ignore rules
│
├── src/                         # Source code
│   ├── __init__.py
│   │
│   ├── loaders/                 # File loaders
│   │   ├── __init__.py
│   │   └── splat_loader.py      # Gaussian Splat loader (.ply, .splat, .luma)
│   │
│   ├── detection/               # Object detection
│   │   ├── __init__.py
│   │   └── object_detector.py   # Grounding DINO + SAM
│   │
│   ├── placement/               # Object placement
│   │   ├── __init__.py
│   │   ├── occupancy_grid.py    # 3D occupancy grid
│   │   └── object_placer.py     # Object placement logic
│   │
│   ├── export/                  # Scene export
│   │   ├── __init__.py
│   │   └── scene_merger.py      # Merge and export scenes
│   │
│   └── utils/                   # Utilities
│       ├── __init__.py
│       └── renderer.py          # Multi-view rendering
│
├── models/                      # Model checkpoints
│   ├── groundingdino/
│   │   ├── config.py
│   │   ├── groundingdino_swint_ogc.pth
│   │   └── GroundingDINO/       # Cloned repository
│   │
│   └── sam/
│       └── sam_vit_h_4b8939.pth
│
├── configs/                     # Configuration files
│   └── default_config.yaml      # Default settings
│
├── examples/                    # Example scripts
│   └── example_usage.py         # Python API examples
│
└── output/                      # Output directory (created at runtime)
    ├── views/                   # Rendered views
    └── *.ply                    # Output splat files
```

## Module Descriptions

### src/loaders/splat_loader.py
- **GaussianSplat**: Data container for Gaussian Splat attributes
- **SplatLoader**: Load .ply, .splat, and .luma files
- **save_splat_ply()**: Save Gaussian Splat to .ply file

### src/detection/object_detector.py
- **ObjectDetector**: Grounding DINO + SAM for object detection
- **MultiViewDetector**: Multi-view object detection and aggregation

### src/placement/occupancy_grid.py
- **OccupancyGrid**: 3D voxel grid for spatial reasoning
- **EmptySpaceFinder**: Find suitable placement positions

### src/placement/object_placer.py
- **Object3D**: 3D object container (mesh/point cloud)
- **ObjectLoader**: Load 3D objects (.glb, .obj, .ply, .stl)
- **ObjectPlacer**: Place objects with collision detection

### src/export/scene_merger.py
- **SceneMerger**: Merge multiple Gaussian Splats
- **SceneComposer**: High-level scene composition
- **merge_splat_files()**: Utility to merge multiple files

### src/utils/renderer.py
- **GaussianRenderer**: Render Gaussian Splats from multiple views

## Data Flow

```
┌─────────────────┐
│ Input Splat     │
│ (.ply/.luma)    │
└────────┬────────┘
         │
         v
┌─────────────────┐
│ SplatLoader     │
│ Parse & Load    │
└────────┬────────┘
         │
         v
┌─────────────────┐
│ GaussianSplat   │
│ Object          │
└────────┬────────┘
         │
         ├──────────────────────┐
         v                      v
┌─────────────────┐    ┌─────────────────┐
│ Renderer        │    │ OccupancyGrid   │
│ Multi-view      │    │ Build 3D grid   │
└────────┬────────┘    └────────┬────────┘
         │                      │
         v                      v
┌─────────────────┐    ┌─────────────────┐
│ ObjectDetector  │    │ EmptySpaceFinder│
│ Detect objects  │    │ Find positions  │
└─────────────────┘    └────────┬────────┘
                                │
                                v
                       ┌─────────────────┐
                       │ ObjectPlacer    │
                       │ Place objects   │
                       └────────┬────────┘
                                │
                                v
                       ┌─────────────────┐
                       │ SceneComposer   │
                       │ Merge splats    │
                       └────────┬────────┘
                                │
                                v
                       ┌─────────────────┐
                       │ Output Scene    │
                       │ (.ply)          │
                       └─────────────────┘
```

## Key Algorithms

### 1. Occupancy Grid Construction
```
For each Gaussian splat:
  - Map world coordinates to grid indices
  - Mark cells as occupied
  - Apply dilation based on splat scale
```

### 2. Empty Space Detection
```
- Invert occupancy grid
- Find connected components (3D)
- Filter by minimum volume
- Rank by size and position
```

### 3. Object Placement
```
- Load 3D object
- Normalize to target size
- Find placement candidates
- Score by: volume, height, constraints
- Check collision-free
- Transform object to position
- Convert to Gaussian representation
```

### 4. Scene Merging
```
- Collect all Gaussian splats
- Concatenate positions, colors, attributes
- Ensure consistent data formats
- Export unified .ply file
```

## Dependencies

### Core
- numpy: Array operations
- torch: Deep learning backend
- open3d: 3D processing

### 3D Processing
- trimesh: Mesh processing
- plyfile: PLY file I/O
- scipy: Scientific computing

### Computer Vision
- opencv-python: Image processing
- Pillow: Image handling

### AI Models
- transformers: Model loading
- segment-anything: SAM
- groundingdino-py: Grounding DINO

### Gaussian Splatting
- gsplat: CUDA-optimized operations

## Configuration

### default_config.yaml
- Device settings (CUDA/CPU)
- Model paths
- Rendering parameters
- Detection thresholds
- Occupancy grid resolution
- Placement constraints
- Export options

## Extension Points

### Adding New File Formats
Extend `SplatLoader._load_*()` methods in `splat_loader.py`

### Custom Placement Strategies
Subclass `EmptySpaceFinder` and override scoring functions

### Additional Detection Models
Implement new detector in `object_detector.py` with same interface

### Export Formats
Add converters in `scene_merger.py` for other 3D formats
