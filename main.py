#!/usr/bin/env python3
"""
3D Gaussian Splat Auto Placement System
Main CLI interface
"""

import argparse
import sys
from pathlib import Path

from src.loaders.splat_loader import SplatLoader
from src.placement.occupancy_grid import OccupancyGrid
from src.placement.object_placer import ObjectLoader, ObjectPlacer
from src.export.scene_merger import SceneComposer
from src.utils.renderer import GaussianRenderer
from src.detection.object_detector import ObjectDetector, MultiViewDetector


def load_splat(args):
    """Load Gaussian Splat"""
    print(f"\n=== Loading Gaussian Splat ===")
    print(f"Input: {args.splat}")

    splat = SplatLoader.load(args.splat)

    print(f"Loaded: {len(splat)} Gaussian splats")
    bounds = splat.get_bounds()
    print(f"Bounds: {bounds[0]} to {bounds[1]}")

    return splat


def detect_objects(args, splat):
    """Detect objects in the scene"""
    print(f"\n=== Detecting Objects ===")

    # Render multiple views
    renderer = GaussianRenderer(splat, img_width=800, img_height=600)
    views = renderer.render_multi_view(
        n_views=args.num_views,
        output_dir=args.output_dir / "views" if args.save_views else None
    )

    # Detect objects
    detector = ObjectDetector(device=args.device)
    multi_view_detector = MultiViewDetector(detector)

    detections = multi_view_detector.detect_multi_view(
        views,
        text_prompt=args.detection_prompt
    )

    print(f"Detected {len(detections)} objects across {len(views)} views")
    return detections


def find_empty_space(args, splat):
    """Find empty spaces in the scene"""
    print(f"\n=== Finding Empty Spaces ===")

    # Create occupancy grid
    bounds = splat.get_bounds()
    grid = OccupancyGrid(bounds, resolution=args.grid_resolution)

    # Mark occupied cells
    grid.mark_occupied_from_splat(splat, dilation_factor=args.dilation_factor)

    # Find empty regions
    regions = grid.find_empty_regions(min_volume=args.min_empty_volume)

    print(f"Found {len(regions)} empty regions")
    for i, region in enumerate(regions[:5]):  # Show top 5
        print(f"  Region {i+1}: center={region['center']}, volume={region['volume']:.3f}m³")

    return grid, regions


def place_asset(args, splat):
    """Place 3D asset in the scene"""
    print(f"\n=== Placing 3D Asset ===")
    print(f"Object: {args.object}")

    # Load object
    obj = ObjectLoader.load(args.object)
    print(f"Object size: {obj.size}")

    # Create occupancy grid
    bounds = splat.get_bounds()
    grid = OccupancyGrid(bounds, resolution=args.grid_resolution)
    grid.mark_occupied_from_splat(splat, dilation_factor=args.dilation_factor)

    # Place object
    placer = ObjectPlacer(grid)

    # Set constraints
    constraints = {}
    if args.place_on_floor:
        constraints['min_height'] = bounds[0][2]
        constraints['max_height'] = bounds[0][2] + 0.5

    # Auto-place
    placed_obj, placement_info = placer.auto_place_object(
        obj,
        target_size=args.object_scale,
        n_candidates=args.num_candidates,
        constraints=constraints if constraints else None
    )

    print(f"Placement position: {placement_info['position']}")
    print(f"Placement score: {placement_info['score']:.2f}")

    # Convert to splat
    object_splat = placer.object_to_splat(placed_obj, density=args.object_density)

    return object_splat, placement_info


def export_scene(args, background_splat, object_splats):
    """Export merged scene"""
    print(f"\n=== Exporting Scene ===")
    print(f"Output: {args.output}")

    # Compose scene
    composer = SceneComposer(background_splat)

    for i, obj_splat in enumerate(object_splats):
        composer.add_object(obj_splat, metadata={'label': f'object_{i}'})

    # Export
    composer.export(args.output)

    print(f"Scene exported successfully!")


def main():
    parser = argparse.ArgumentParser(
        description='3D Gaussian Splat Auto Placement System'
    )

    # Common arguments
    parser.add_argument('--splat', type=str, required=True,
                       help='Input Gaussian Splat file (.ply, .splat, .luma)')
    parser.add_argument('--output', type=str, required=True,
                       help='Output file path (.ply)')
    parser.add_argument('--device', type=str, default='cuda',
                       choices=['cuda', 'cpu'],
                       help='Device to run on')

    # Object placement arguments
    parser.add_argument('--object', type=str,
                       help='3D object file to place (.glb, .obj, .ply)')
    parser.add_argument('--object-scale', type=float, default=1.0,
                       help='Target object size (max dimension in meters)')
    parser.add_argument('--object-density', type=int, default=1000,
                       help='Points per cubic meter for object')

    # Detection arguments
    parser.add_argument('--detect', action='store_true',
                       help='Run object detection')
    parser.add_argument('--detection-prompt', type=str,
                       default='object . furniture . floor . wall',
                       help='Detection text prompt')
    parser.add_argument('--num-views', type=int, default=8,
                       help='Number of views for detection')
    parser.add_argument('--save-views', action='store_true',
                       help='Save rendered views')

    # Occupancy grid arguments
    parser.add_argument('--grid-resolution', type=float, default=0.1,
                       help='Occupancy grid resolution (meters)')
    parser.add_argument('--dilation-factor', type=float, default=1.5,
                       help='Dilation factor for occupied regions')
    parser.add_argument('--min-empty-volume', type=float, default=0.01,
                       help='Minimum empty region volume (cubic meters)')

    # Placement arguments
    parser.add_argument('--place-on-floor', action='store_true',
                       help='Place object on floor')
    parser.add_argument('--num-candidates', type=int, default=5,
                       help='Number of placement candidates to evaluate')

    # Output arguments
    parser.add_argument('--output-dir', type=str, default='output',
                       help='Output directory for intermediate results')

    # Mode selection
    parser.add_argument('--mode', type=str,
                       choices=['full', 'detect', 'place', 'merge'],
                       default='full',
                       help='Operation mode')

    args = parser.parse_args()

    # Create output directory
    args.output_dir = Path(args.output_dir)
    args.output_dir.mkdir(parents=True, exist_ok=True)

    try:
        # Load splat
        splat = load_splat(args)

        # Run based on mode
        if args.mode == 'detect':
            # Object detection only
            detections = detect_objects(args, splat)
            print(f"\nDetection complete: {len(detections)} objects found")

        elif args.mode == 'place':
            # Place object
            if not args.object:
                print("Error: --object required for place mode")
                sys.exit(1)

            object_splat, info = place_asset(args, splat)
            export_scene(args, splat, [object_splat])

        elif args.mode == 'merge':
            # Merge multiple splat files
            print("Merge mode not yet implemented")

        else:  # full mode
            # Full pipeline
            if args.detect:
                detections = detect_objects(args, splat)

            if args.object:
                # Find empty space and place object
                grid, regions = find_empty_space(args, splat)
                object_splat, info = place_asset(args, splat)
                export_scene(args, splat, [object_splat])
            else:
                # Just analyze empty space
                grid, regions = find_empty_space(args, splat)

        print("\n=== Complete ===")

    except Exception as e:
        print(f"\nError: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)


if __name__ == '__main__':
    main()
