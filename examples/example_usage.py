#!/usr/bin/env python3
"""
Example usage of the 3D Gaussian Splat Auto Placement System
"""

import sys
sys.path.insert(0, '..')

from src.loaders.splat_loader import SplatLoader, save_splat_ply
from src.placement.occupancy_grid import OccupancyGrid, EmptySpaceFinder
from src.placement.object_placer import ObjectLoader, ObjectPlacer
from src.export.scene_merger import SceneComposer
from src.utils.renderer import GaussianRenderer
from src.detection.object_detector import ObjectDetector, MultiViewDetector


def example_1_load_and_visualize():
    """Example 1: Load and visualize Gaussian Splat"""
    print("=== Example 1: Load and Visualize ===")

    # Load splat
    splat = SplatLoader.load("path/to/scene.ply")

    print(f"Loaded {len(splat)} Gaussian splats")
    print(f"Bounds: {splat.get_bounds()}")

    # Convert to point cloud
    pcd = splat.to_point_cloud()

    # Visualize with Open3D
    import open3d as o3d
    o3d.visualization.draw_geometries([pcd])


def example_2_find_empty_spaces():
    """Example 2: Find empty spaces in scene"""
    print("\n=== Example 2: Find Empty Spaces ===")

    # Load scene
    splat = SplatLoader.load("path/to/scene.ply")

    # Create occupancy grid
    bounds = splat.get_bounds()
    grid = OccupancyGrid(bounds, resolution=0.1)

    # Mark occupied regions
    grid.mark_occupied_from_splat(splat, dilation_factor=1.5)

    # Find empty regions
    regions = grid.find_empty_regions(min_volume=0.05)

    print(f"Found {len(regions)} empty regions:")
    for i, region in enumerate(regions[:5]):
        print(f"  {i+1}. Center: {region['center']}, Volume: {region['volume']:.3f} m³")


def example_3_place_single_object():
    """Example 3: Place a single object"""
    print("\n=== Example 3: Place Single Object ===")

    # Load scene
    splat = SplatLoader.load("path/to/scene.ply")

    # Create occupancy grid
    bounds = splat.get_bounds()
    grid = OccupancyGrid(bounds, resolution=0.1)
    grid.mark_occupied_from_splat(splat)

    # Load object
    obj = ObjectLoader.load("path/to/chair.glb")

    # Place object
    placer = ObjectPlacer(grid)
    placed_obj, info = placer.auto_place_object(
        obj,
        target_size=1.0,
        n_candidates=5
    )

    print(f"Placed at: {info['position']}")
    print(f"Score: {info['score']:.2f}")

    # Convert to splat
    object_splat = placer.object_to_splat(placed_obj)

    # Merge and export
    composer = SceneComposer(splat)
    composer.add_object(object_splat, metadata={'label': 'chair'})
    composer.export("output_with_chair.ply")

    print("Exported: output_with_chair.ply")


def example_4_detect_objects():
    """Example 4: Detect objects in scene"""
    print("\n=== Example 4: Detect Objects ===")

    # Load scene
    splat = SplatLoader.load("path/to/scene.ply")

    # Render multiple views
    renderer = GaussianRenderer(splat, img_width=800, img_height=600)
    views = renderer.render_multi_view(n_views=8)

    # Detect objects
    detector = ObjectDetector(device='cuda')
    multi_view_detector = MultiViewDetector(detector)

    detections = multi_view_detector.detect_multi_view(
        views,
        text_prompt="chair . table . furniture"
    )

    print(f"Detected {len(detections)} objects")

    for i, det in enumerate(detections[:5]):
        print(f"  {i+1}. {det['label']} (confidence: {det['confidence']:.2f})")


def example_5_place_multiple_objects():
    """Example 5: Place multiple objects"""
    print("\n=== Example 5: Place Multiple Objects ===")

    # Load scene
    splat = SplatLoader.load("path/to/scene.ply")

    # Create occupancy grid
    bounds = splat.get_bounds()
    grid = OccupancyGrid(bounds, resolution=0.1)
    grid.mark_occupied_from_splat(splat)

    # Create composer
    composer = SceneComposer(splat)

    # Place multiple objects
    objects = [
        ("path/to/chair.glb", 0.8, "chair"),
        ("path/to/table.obj", 1.2, "table"),
        ("path/to/lamp.ply", 0.5, "lamp")
    ]

    placer = ObjectPlacer(grid)

    for obj_path, size, label in objects:
        print(f"\nPlacing {label}...")

        # Load object
        obj = ObjectLoader.load(obj_path)

        # Place
        placed_obj, info = placer.auto_place_object(
            obj,
            target_size=size,
            n_candidates=5
        )

        print(f"  Position: {info['position']}")

        # Convert to splat
        object_splat = placer.object_to_splat(placed_obj)

        # Add to scene
        composer.add_object(object_splat, metadata={'label': label})

        # Update occupancy grid
        grid.mark_occupied_from_splat(object_splat)

    # Export
    composer.export("output_with_multiple_objects.ply")
    print("\nExported: output_with_multiple_objects.ply")


def example_6_custom_placement():
    """Example 6: Custom placement with constraints"""
    print("\n=== Example 6: Custom Placement ===")

    # Load scene
    splat = SplatLoader.load("path/to/scene.ply")

    # Create occupancy grid
    bounds = splat.get_bounds()
    grid = OccupancyGrid(bounds, resolution=0.1)
    grid.mark_occupied_from_splat(splat)

    # Load object
    obj = ObjectLoader.load("path/to/object.glb")

    # Find placement with constraints
    finder = EmptySpaceFinder(grid)

    constraints = {
        'min_height': bounds[0][2],  # Floor level
        'max_height': bounds[0][2] + 0.5,  # 50cm from floor
    }

    candidates = finder.find_placement_positions(
        object_size=obj.size,
        n_positions=10,
        constraints=constraints
    )

    print(f"Found {len(candidates)} candidates on floor")

    # Select best position
    if candidates:
        best = candidates[0]
        print(f"Best position: {best['position']}")
        print(f"Score: {best['score']:.2f}")

        # Manual placement
        placer = ObjectPlacer(grid)
        placer.place_object(obj, best['position'], on_floor=True)

        # Convert and export
        object_splat = placer.object_to_splat(obj)

        composer = SceneComposer(splat)
        composer.add_object(object_splat)
        composer.export("output_custom_placement.ply")


if __name__ == '__main__':
    print("3D Gaussian Splat Auto Placement - Example Usage\n")

    # Run examples
    # Uncomment the example you want to run

    # example_1_load_and_visualize()
    # example_2_find_empty_spaces()
    # example_3_place_single_object()
    # example_4_detect_objects()
    # example_5_place_multiple_objects()
    # example_6_custom_placement()

    print("\nTo run an example, uncomment it in the main block")
