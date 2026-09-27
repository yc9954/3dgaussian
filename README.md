<h1 align="center">3D Gaussian Splat Auto Placement</h1>

<p align="center">
  <a href="LICENSE"><img src="https://img.shields.io/badge/license-MIT-08C?style=flat" alt="MIT" /></a>
  <img src="https://img.shields.io/badge/Python-3.8%2B-4493F8?style=flat" alt="Python 3.8+" />
  <img src="https://img.shields.io/badge/NumPy%20%C2%B7%20SciPy%20%C2%B7%20trimesh-4493F8?style=flat" alt="NumPy, SciPy, trimesh" />
  <img src="https://img.shields.io/badge/inference%20only-no%20training-4493F8?style=flat" alt="Inference only, no training" />
</p>

<p align="center">
  <strong>Put a 3D asset into a Gaussian Splat scene where it actually fits, without training anything.</strong><br/>
  Load a splat `.ply`, voxelise it into an occupancy grid, find the empty regions, drop a `.glb` / `.obj` mesh<br/>
  into the best one without collisions, convert it to Gaussians and write one merged `.ply` back out.<br/>
  An optional second mode renders views and runs Grounding DINO + SAM to detect what is already in the room.
</p>

<h3 align="center"><a href="#getting-started"><ins>Getting started</ins></a></h3>

## Features

- **Splat loading without a renderer.** `SplatLoader` parses standard 3DGS `.ply` (positions, `f_dc_*` spherical-harmonic colour or RGB, opacity, `scale_*`, `rot_*`), the compact `.splat` format and Luma `.luma` exports (treated as PLY). Open3D is optional; only conversion to a point cloud and rendering need it.
- **Occupancy grid and empty-space search.** `OccupancyGrid` voxelises the scene at `--grid-resolution` (default 0.1 m), dilates occupied cells by `--dilation-factor`, and labels empty regions with connected components. Regions smaller than `--min-empty-volume` are dropped.
- **Collision-checked auto placement.** `ObjectPlacer.auto_place_object` normalises the mesh to `--object-scale` metres, scores `--num-candidates` positions by region volume, height and constraints, and rejects any that intersect occupied voxels. `--place-on-floor` restricts candidates to the bottom 0.5 m of the scene.
- **Mesh to Gaussians.** The placed mesh is surface-sampled with trimesh at `--object-density` points per cubic metre, colours are taken from the texture, vertex colours or material, and each point becomes a small Gaussian so the merged file opens in any splat viewer.
- **Scene merging and export.** `SceneComposer` concatenates the background splat and every placed object and saves binary or `--ascii` PLY. A `placement_info.json` (position, score, region, all candidates) and a matplotlib figure (top view, side view, 3D view) are written to `--output-dir`.
- **Mode 2: detection-guided placement.** With `--detect`, `GaussianRenderer` (Open3D) renders `--num-views` views around the scene, `ObjectDetector` runs Grounding DINO with a text prompt and SAM for masks, and `MultiViewDetector` aggregates the hits. Models load lazily; a heuristic fallback runs when the checkpoints are missing.

**Also included**

- `examples/sparse_scene.ply` (620 points), `examples/test_scene.ply` and `examples/test_chair.glb` (280 vertices) so the basic mode runs immediately.
- `demo_mode2_simulation.py`, a CPU-only walkthrough of what Mode 2 does with detections simulated from point positions.
- Korean write-ups of what does and does not require learning (`EXPLANATION.md`, `MODE2_EXPLANATION.md`) and the recorded test runs (`TEST_RESULTS.md`, `MODE2_DEMO_RESULTS.md`).

---

## How it works

```text
scene.ply ──▶ SplatLoader ──▶ GaussianSplat (xyz, rgb, opacity, scale, rot)
                                   │
                                   ├──▶ OccupancyGrid ──▶ find_empty_regions()   (Mode 1, pure geometry)
                                   │        │
chair.glb ──▶ ObjectLoader ──▶ Object3D ──▶ ObjectPlacer.auto_place_object()
                                   │        │   normalise → score candidates → collision check
                                   │        ▼
                                   │   object_to_splat()  (trimesh surface sampling + colours)
                                   │        │
                                   └──▶ SceneComposer.compose() ──▶ save_splat_ply() ──▶ merged.ply
                                                                       + placement_info.json
   optional (--detect, Mode 2):
   GaussianRenderer (Open3D) ──▶ N views ──▶ Grounding DINO + SAM ──▶ MultiViewDetector
```

1. **Load.** `main.py` reads the splat and prints its point count and bounds.
2. **Grid.** The bounds become a voxel grid; every Gaussian marks its cell (plus dilation). Connected components of free cells are the candidate regions.
3. **Place.** The object is scaled so its largest dimension equals `--object-scale`, collision-free candidate positions are scored, the best one wins, and the mesh is transformed there.
4. **Convert and merge.** The mesh is sampled into coloured points, wrapped as Gaussians, appended to the background and written to `--output`.
5. **Detect (optional).** In `--mode detect` or with `--detect`, views are rendered and passed through Grounding DINO and SAM. Detections are currently reported, not yet used to change the placement score.

<details>
<summary><strong>Mode 1 vs Mode 2</strong></summary>

| | Mode 1 (default) | Mode 2 (`--detect`) |
| --- | --- | --- |
| Needs | numpy, scipy, trimesh, plyfile, opencv | plus Open3D, torch, Grounding DINO, SAM checkpoints |
| Learning | none, pure geometry | pre-trained detectors, no training here |
| Understands | free volume only | labels such as chair, table, wall in rendered views |
| Recorded run (`TEST_RESULTS.md`) | placed the test chair in `sparse_scene.ply` in about 2 s, under 100 MB, no GPU | failed on a headless box without Open3D; `demo_mode2_simulation.py` shows the intended flow |

</details>

---

## Tech stack

<p>
  <kbd>Python&nbsp;3.8+</kbd> &nbsp; <kbd>NumPy</kbd> &nbsp; <kbd>SciPy</kbd> &nbsp; <kbd>trimesh</kbd> &nbsp; <kbd>plyfile</kbd> &nbsp; <kbd>OpenCV</kbd> &nbsp; <kbd>matplotlib</kbd> &nbsp;
  <kbd>Open3D&nbsp;(optional)</kbd> &nbsp; <kbd>PyTorch&nbsp;2</kbd> &nbsp; <kbd>Grounding&nbsp;DINO</kbd> &nbsp; <kbd>Segment&nbsp;Anything</kbd> &nbsp; <kbd>PyYAML</kbd>
</p>

---

## Getting started

**Prerequisites**

- Python 3.8+ (Open3D wheels are not available for 3.13; use 3.11 or 3.12 if you want Mode 2).
- For Mode 2: a CUDA GPU with about 8 GB of memory, or `--device cpu`.

```bash
git clone https://github.com/yc9954/3dgaussian.git
cd 3dgaussian

# Everything, including checkpoints (~3 GB for SAM ViT-H + Grounding DINO)
chmod +x setup.sh && ./setup.sh
source venv/bin/activate

# Or just the geometric mode
python3 -m venv venv && source venv/bin/activate
pip install numpy scipy trimesh plyfile opencv-python matplotlib pyyaml
```

`setup.sh` creates `venv/`, installs PyTorch (CUDA 11.8 on Linux, default wheels on macOS), tries `requirements.txt` with and without Open3D, clones and builds GroundingDINO into `models/groundingdino/` with `--no-build-isolation`, and downloads `sam_vit_h_4b8939.pth` and `groundingdino_swint_ogc.pth`.

**Run the recorded test**

```bash
python3 main.py \
  --splat examples/sparse_scene.ply \
  --object examples/test_chair.glb \
  --output output/result.ply \
  --mode place --object-scale 0.8 --grid-resolution 0.3 --dilation-factor 0.0
```

**Other invocations**

```bash
# Analyse empty regions only
python main.py --splat scene.ply --output analysis.ply --grid-resolution 0.1 --min-empty-volume 0.1

# Floor placement with finer grid and more candidates
python main.py --splat scene.ply --object furniture.obj --output merged.ply \
  --object-scale 1.5 --place-on-floor --grid-resolution 0.05 --num-candidates 10

# Mode 2: render 16 views, detect, then place
python main.py --splat scene.ply --object chair.glb --output result.ply \
  --detect --num-views 16 --detection-prompt "chair . table . furniture" --save-views

# Place a second object into the merged result
python main.py --splat merged.ply --object table.obj --output final.ply
```

Open the output in [antimatter15 splat viewer](https://antimatter15.com/splat/), [SuperSplat](https://playcanvas.com/supersplat) or Luma, or with Open3D via `splat.to_point_cloud()`. Splat sources: Luma AI exports, `ns-export gaussian-splat` from Nerfstudio, or any 3DGS training run.

| Flag | Default | Notes |
| --- | --- | --- |
| `--mode` | `full` | `full`, `place`, `detect`; `merge` prints "not yet implemented". |
| `--object-scale` | `2.0` | Target max dimension in metres. |
| `--object-density` | `10000` | Points per m³ when converting the mesh. |
| `--grid-resolution` / `--dilation-factor` / `--min-empty-volume` | `0.1` / `1.5` / `0.01` | Occupancy grid. Lower dilation or coarser grid if "No empty spaces found". |
| `--num-views` / `--detection-prompt` | `8` / `object . furniture . floor . wall` | Mode 2 only. Fewer views if CUDA runs out of memory. |
| `--device` | `cuda` | `cpu` works for Mode 2 too, slowly. |
| `--ascii` | off | ASCII PLY for viewers that reject binary. |

`configs/default_config.yaml` mirrors these defaults plus model paths, but `main.py` currently reads its settings from the CLI, not from the YAML.

---

## Building and testing

`DEVELOPMENT.md` describes a `black` / `flake8` / `mypy` / `pytest` workflow, but no `tests/` directory or `setup.py` is committed yet. The runnable checks are the recorded commands in `TEST_RESULTS.md` and:

```bash
python3 demo_mode2_simulation.py     # CPU-only Mode 2 walkthrough on examples/sparse_scene.ply
python3 examples/example_usage.py    # Python API examples (edit the paths first)
```

---

## Repository structure

| Path | What lives there |
| --- | --- |
| `main.py` | CLI: load, find empty space, place, detect, export. |
| `src/loaders/splat_loader.py` | `GaussianSplat`, `SplatLoader` (`.ply`, `.splat`, `.luma`), `save_splat_ply`. |
| `src/placement/occupancy_grid.py` | `OccupancyGrid` (voxelise, dilate, connected components, collision test), `EmptySpaceFinder` (scored positions, floor positions). |
| `src/placement/object_placer.py` | `Object3D`, `ObjectLoader` (`.glb`, `.obj`, `.ply`, `.stl` via trimesh), `ObjectPlacer` (normalise, place, auto-place, `object_to_splat`). |
| `src/export/scene_merger.py` | `SceneMerger`, `SceneComposer`, `merge_splat_files`. |
| `src/utils/renderer.py` | `GaussianRenderer`: Open3D multi-view and depth rendering for Mode 2. |
| `src/detection/object_detector.py` | `ObjectDetector` (Grounding DINO + SAM, lazy load, fallback), `MultiViewDetector`. |
| `configs/default_config.yaml` | Reference defaults and checkpoint paths. |
| `examples/` | Test splats, the test chair, `example_usage.py`. |
| `setup.sh`, `requirements.txt` | Environment and checkpoint setup. |
| `EXPLANATION.md`, `MODE2_EXPLANATION.md`, `TEST_RESULTS.md`, `MODE2_DEMO_RESULTS.md` | Design notes and recorded runs (Korean). |
| `DEVELOPMENT.md`, `PROJECT_STRUCTURE.md`, `QUICKSTART.md` | Earlier developer docs; superseded by this README where they disagree. |

---

## Project status

**Working today.** Mode 1 end to end: PLY/splat loading, occupancy grid, empty-region search, collision-free placement, mesh-to-Gaussian conversion, merge and export. Verified on the bundled `sparse_scene.ply` + `test_chair.glb` (recorded in `TEST_RESULTS.md`).

**Partially wired.** Mode 2 renders views and runs the detectors, but `aggregate_3d_detections` results do not yet feed the placement scorer; placement after `--detect` is the same geometric search as Mode 1. The only Mode 2 run on record is the simulated `demo_mode2_simulation.py`. `--mode merge` is a stub.

**Known limitations.** Object-to-splat conversion is a point sampling with uniform small Gaussians, not a fitted splat, so inserted objects look coarser than the scene. Visibility testing is basic and there is no physics. `gsplat` is listed in `requirements.txt` but not imported anywhere yet. `.luma` support assumes the file is a PLY.

**Credits.** [3D Gaussian Splatting](https://github.com/graphdeco-inria/gaussian-splatting) (Kerbl et al.), [gsplat](https://github.com/nerfstudio-project/gsplat), [Nerfstudio](https://github.com/nerfstudio-project/nerfstudio), [Grounding DINO](https://github.com/IDEA-Research/GroundingDINO), [Segment Anything](https://github.com/facebookresearch/segment-anything).

---

## License

[MIT](LICENSE).
