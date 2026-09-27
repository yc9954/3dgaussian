<h1 align="center">3D Gaussian Splat Auto Placement</h1>

<p align="center">
  <a href="LICENSE"><img src="https://img.shields.io/badge/license-MIT-08C?style=flat" alt="MIT" /></a>
  <img src="https://img.shields.io/badge/Python-3.8%2B-4493F8?style=flat" alt="Python 3.8+" />
  <img src="https://img.shields.io/badge/NumPy%20%C2%B7%20SciPy%20%C2%B7%20trimesh-4493F8?style=flat" alt="NumPy, SciPy, trimesh" />
  <img src="https://img.shields.io/badge/inference%20only-no%20training-4493F8?style=flat" alt="Inference only, no training" />
  <img src="https://img.shields.io/badge/Mode%201-CPU%2C%20~2%20s-08C?style=flat" alt="Mode 1 runs on CPU in about 2 seconds" />
</p>

<p align="center">
  <strong>Put a 3D asset into a Gaussian Splat scene where it actually fits, without training anything.</strong><br/>
  Load a splat <code>.ply</code>, voxelise it into an occupancy grid, find the empty regions, drop a <code>.glb</code> / <code>.obj</code> mesh<br/>
  into the best one without collisions, convert it to Gaussians and write one merged <code>.ply</code> back out.<br/>
  An optional second mode renders views and runs Grounding DINO + SAM to detect what is already in the room.
</p>

<h3 align="center"><a href="#getting-started"><ins>Getting started</ins></a></h3>

<p align="center">
  <img src="docs/overview.png" alt="The 50,000-Gaussian test scene before and after the chair is auto-placed, the chair's path from mesh to surface samples to Gaussians, and top views of both bundled scenes with the scored candidate positions" width="960" />
</p>

<p align="center">
  <sub>All figures on this page come from running <code>main.py</code> on the bundled <code>examples/</code> files on a laptop CPU and plotting the resulting <code>merged.ply</code>, <code>placement_info.json</code> and the same <code>OccupancyGrid</code> the CLI builds. Nothing is a mock-up.</sub>
</p>

## Features

<table>
<tr>
<td width="50%" valign="middle">

### Collision-checked auto placement

`ObjectPlacer.auto_place_object` normalises the mesh to `--object-scale` metres, samples `--num-candidates` positions inside the largest free regions, scores them by region volume, height and constraints, and rejects any whose box intersects an occupied voxel. `--place-on-floor` restricts candidates to the bottom 0.5 m of the scene.

Left: `examples/test_scene.ply`, a 50,000-Gaussian box room. Right: the merged output with the 1,626-Gaussian chair at `(2.5, 2.5, 1.6)` m, the centre of the only free region.

</td>
<td width="50%">
  <img src="docs/placement-result.png" alt="Input room of 50,000 Gaussians beside the merged output with the placed chair and its bounding box" width="100%" />
</td>
</tr>
<tr>
<td width="50%" valign="middle">

### Occupancy grid and empty-space search

`OccupancyGrid` voxelises the scene at `--grid-resolution` (default 0.1 m), dilates occupied cells by `--dilation-factor` times each Gaussian's largest scale, and labels free cells with `scipy.ndimage.label`. Regions smaller than `--min-empty-volume` are dropped; the rest are sorted by volume.

Here the grid is 25 x 25 x 15 cells at 0.2 m with 1,969 occupied cells. The walls and floor are solid; the one free region (59 m³) holds all eight collision-free candidates.

</td>
<td width="50%">
  <img src="docs/occupancy-grid.png" alt="Top-down occupancy counts, a horizontal slice with the free region and scored candidates, and a side slice showing the placed box" width="100%" />
</td>
</tr>
<tr>
<td width="50%" valign="middle">

### Mesh to Gaussians

`object_to_splat` surface-samples the placed mesh with trimesh (`--object-density` points per m³, converted to a per-area budget), takes colours from the texture, vertex colours or material, and wraps each point as a small isotropic Gaussian with full opacity so the merged file opens in any splat viewer.

The bundled chair is 280 vertices and 536 faces with vertex colours; it becomes 1,626 Gaussians.

</td>
<td width="50%">
  <img src="docs/mesh-to-splat.png" alt="The test chair as a mesh, as coloured surface samples, and as soft Gaussians" width="100%" />
</td>
</tr>
<tr>
<td width="50%" valign="middle">

### Two bundled scenes that run immediately

`examples/sparse_scene.ply` (620 points, walls only) reproduces the run recorded in `TEST_RESULTS.md`: chair at `(3.006, 2.995, 1.511)`, score 970.04, region 96.6 m³, 1,905 points out. `examples/test_scene.ply` (50,000 points, walls and floor) gives score 596.31 and a 2.3 MB merged file in about 3 s.

Blue rings are the scored candidates written to `placement_info.json`; the orange square is the winner.

</td>
<td width="50%">
  <img src="docs/top-view.png" alt="Top views of the sparse scene and the dense test scene after placement, with candidate rings" width="100%" />
</td>
</tr>
<tr>
<td width="50%" valign="middle">

### Mode 2: detection-guided placement

With `--detect`, `GaussianRenderer` (Open3D) renders `--num-views` views around the scene, `ObjectDetector` runs Grounding DINO with a text prompt and SAM for masks, and `MultiViewDetector` aggregates the hits. Models load lazily; a heuristic fallback runs when the checkpoints are missing.

Today the detections are printed, not fed into the placement score; the placement after `--detect` is the same geometric search as Mode 1.

</td>
<td width="50%">
  <img src="docs/pipeline.png" alt="Mode 1 pipeline from SplatLoader to SceneComposer, with the Mode 2 detection branch below it" width="100%" />
</td>
</tr>
</table>

**Also in the box**

- **Splat loading without a renderer.** `SplatLoader` parses standard 3DGS `.ply` (positions, `f_dc_*` spherical-harmonic colour or RGB, opacity, `scale_*`, `rot_*`), the compact `.splat` format and Luma `.luma` exports (treated as PLY). Open3D is optional; only conversion to a point cloud and Mode 2 rendering need it.
- **Scene merging and export.** `SceneComposer` concatenates the background splat and every placed object and saves binary or `--ascii` PLY. A `placement_info.json` (position, score, region, all candidates) and a quick matplotlib figure (top, side and 3D view) are written to `--output-dir`.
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
| Needs | numpy, scipy, scikit-learn, trimesh, plyfile, opencv, matplotlib | plus Open3D, torch, Grounding DINO, SAM checkpoints |
| Learning | none, pure geometry | pre-trained detectors, no training here |
| Understands | free volume only | labels such as chair, table, wall in rendered views |
| Recorded runs | both bundled scenes, see the table below | failed on a headless box without Open3D; `demo_mode2_simulation.py` shows the intended flow |

</details>

---

## Recorded runs

Both runs below were made on an Apple Silicon Mac, Python 3.12, CPU only, from a clean clone. They are what the figures show.

| Scene | Flags | Placed at (m) | Score | Region | Output | Time |
| --- | --- | --- | --- | --- | --- | --- |
| `sparse_scene.ply` (620 pts) + `test_chair.glb` | `--mode place --object-scale 0.8 --grid-resolution 0.3 --dilation-factor 0.0` | `(3.006, 2.995, 1.511)` | 970.04 | 96.6 m³ (20 x 20 x 10 cells) | 1,905 pts, 0.09 MB | ~2 s |
| `test_scene.ply` (50,000 pts) + `test_chair.glb` | `--mode full --object-scale 0.9 --grid-resolution 0.2 --dilation-factor 0.0 --num-candidates 8` | `(2.500, 2.500, 1.600)` | 596.31 | 59.2 m³ (25 x 25 x 15 cells) | 51,626 pts, 2.31 MB | ~3 s |

The first row matches the run recorded in `TEST_RESULTS.md` exactly. Adding `--place-on-floor` to the second run found no position: the constraint keeps the object *centre* within 0.5 m of the floor, but the 0.9 m tall chair then overlaps the occupied floor cells, so every candidate fails the collision check. Placing tall objects on the floor needs the constraint to be applied to the object's bottom face; see Known limitations.

---

## Tech stack

<p>
  <kbd>Python&nbsp;3.8+</kbd> &nbsp; <kbd>NumPy</kbd> &nbsp; <kbd>SciPy</kbd> &nbsp; <kbd>scikit-learn</kbd> &nbsp; <kbd>trimesh</kbd> &nbsp; <kbd>plyfile</kbd> &nbsp; <kbd>OpenCV</kbd> &nbsp; <kbd>matplotlib</kbd> &nbsp;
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

# Or just the geometric mode (this is all the recorded runs needed)
python3 -m venv venv && source venv/bin/activate
pip install numpy scipy scikit-learn trimesh plyfile opencv-python-headless matplotlib pyyaml
```

`setup.sh` creates `venv/`, installs PyTorch (CUDA 11.8 on Linux, default wheels on macOS), tries `requirements.txt` with and without Open3D, clones and builds GroundingDINO into `models/groundingdino/` with `--no-build-isolation`, and downloads `sam_vit_h_4b8939.pth` and `groundingdino_swint_ogc.pth`. `scikit-learn` is required even in Mode 1 because `occupancy_grid.py` imports `DBSCAN` at module load.

**Run the recorded tests**

```bash
python3 main.py \
  --splat examples/sparse_scene.ply \
  --object examples/test_chair.glb \
  --output output/result.ply \
  --mode place --object-scale 0.8 --grid-resolution 0.3 --dilation-factor 0.0

python3 main.py \
  --splat examples/test_scene.ply \
  --object examples/test_chair.glb \
  --output output/result_dense.ply \
  --mode full --object-scale 0.9 --grid-resolution 0.2 --dilation-factor 0.0 --num-candidates 8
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
| `--num-candidates` | `5` | Candidate positions scored per run; all of them are written to `placement_info.json`. |
| `--num-views` / `--detection-prompt` | `8` / `object . furniture . floor . wall` | Mode 2 only. Fewer views if CUDA runs out of memory. |
| `--device` | `cuda` | `cpu` works for Mode 2 too, slowly. |
| `--ascii` | off | ASCII PLY for viewers that reject binary. |

`configs/default_config.yaml` mirrors these defaults plus model paths, but `main.py` currently reads its settings from the CLI, not from the YAML.

---

## Building and testing

`DEVELOPMENT.md` describes a `black` / `flake8` / `mypy` / `pytest` workflow, but no `tests/` directory or `setup.py` is committed yet. The runnable checks are the two recorded commands above and:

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
| `examples/` | `sparse_scene.ply` (620 pts), `test_scene.ply` (50,000 pts), `test_chair.glb` (280 vertices), `example_usage.py`. |
| `docs/` | The figures in this README, plotted from the two recorded runs (`overview.png`, `placement-result.png`, `occupancy-grid.png`, `mesh-to-splat.png`, `top-view.png`, `pipeline.png`). |
| `setup.sh`, `requirements.txt` | Environment and checkpoint setup. |
| `EXPLANATION.md`, `MODE2_EXPLANATION.md`, `TEST_RESULTS.md`, `MODE2_DEMO_RESULTS.md` | Design notes and recorded runs (Korean). |
| `DEVELOPMENT.md`, `PROJECT_STRUCTURE.md`, `QUICKSTART.md` | Earlier developer docs; superseded by this README where they disagree. |

---

## Project status

**Working today.** Mode 1 end to end: PLY/splat loading, occupancy grid, empty-region search, collision-free placement, mesh-to-Gaussian conversion, merge and export. Verified on both bundled scenes (table above); the sparse-scene numbers match `TEST_RESULTS.md`.

**Partially wired.** Mode 2 renders views and runs the detectors, but `aggregate_3d_detections` results do not yet feed the placement scorer; placement after `--detect` is the same geometric search as Mode 1. The only Mode 2 run on record is the simulated `demo_mode2_simulation.py`. `--mode merge` is a stub.

**Known limitations.** Object-to-splat conversion is a point sampling with uniform small Gaussians, not a fitted splat, so inserted objects look coarser than the scene. Candidates are placed at the *centre* height of a free region, so in an empty room the object floats mid-air (as in the figures) unless `--place-on-floor` is used, and `--place-on-floor` constrains the object centre rather than its bottom face, which makes tall objects fail the collision check against the floor. Visibility testing is basic and there is no physics. `gsplat` is listed in `requirements.txt` but not imported anywhere yet. `.luma` support assumes the file is a PLY. The matplotlib figure `main.py` writes draws the scene so faintly it is hard to read; the figures in `docs/` were plotted separately from the same outputs.

**Credits.** [3D Gaussian Splatting](https://github.com/graphdeco-inria/gaussian-splatting) (Kerbl et al.), [gsplat](https://github.com/nerfstudio-project/gsplat), [Nerfstudio](https://github.com/nerfstudio-project/nerfstudio), [Grounding DINO](https://github.com/IDEA-Research/GroundingDINO), [Segment Anything](https://github.com/facebookresearch/segment-anything).

---

## License

[MIT](LICENSE).
