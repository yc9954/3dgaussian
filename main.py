#!/usr/bin/env python3
"""
3D Gaussian Splat Auto Placement System
Main CLI interface
"""

import argparse
import sys
from pathlib import Path
import numpy as np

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

    position = placement_info['position']
    print(f"\n{'='*60}")
    print(f"✓ 배치 완료!")
    print(f"{'='*60}")
    print(f"배치 위치 (X, Y, Z): [{position[0]:.3f}, {position[1]:.3f}, {position[2]:.3f}]")
    print(f"배치 점수: {placement_info['score']:.2f}")
    print(f"오브젝트 크기: {obj.size}")
    print(f"영역 볼륨: {placement_info['region']['volume']:.3f} m³")
    print(f"{'='*60}\n")

    # Save placement info to JSON
    import json
    placement_file = args.output_dir / "placement_info.json"
    placement_data = {
        'position': position.tolist() if hasattr(position, 'tolist') else list(position),
        'score': float(placement_info['score']),
        'object_size': obj.size.tolist() if hasattr(obj.size, 'tolist') else list(obj.size),
        'region': {
            'center': placement_info['region']['center'].tolist(),
            'size': placement_info['region']['size'].tolist(),
            'volume': float(placement_info['region']['volume'])
        },
        'all_candidates': [
            {
                'position': c['position'].tolist() if hasattr(c['position'], 'tolist') else list(c['position']),
                'score': float(c['score'])
            }
            for c in placement_info.get('all_candidates', [])
        ]
    }
    with open(placement_file, 'w') as f:
        json.dump(placement_data, f, indent=2)
    print(f"배치 정보 저장: {placement_file}")

    # Create visualization
    try:
        create_placement_visualization(splat, position, obj.size, args.output_dir)
    except Exception as e:
        print(f"시각화 생성 실패 (선택사항): {e}")

    # Convert to splat
    object_splat = placer.object_to_splat(placed_obj, density=args.object_density)

    return object_splat, placement_info


def create_placement_visualization(splat, position, object_size, output_dir):
    """Create visualization of placement location"""
    try:
        import matplotlib.pyplot as plt
        from mpl_toolkits.mplot3d import Axes3D
        
        # Get scene bounds
        bounds = splat.get_bounds()
        scene_center = (bounds[0] + bounds[1]) / 2
        scene_size = bounds[1] - bounds[0]
        
        # Sample some points from splat for visualization
        n_sample = min(50000, len(splat))
        indices = np.random.choice(len(splat), n_sample, replace=False)
        sample_points = splat.xyz[indices]
        
        # Create figure
        fig = plt.figure(figsize=(15, 5))
        
        # Top view (XY plane)
        ax1 = fig.add_subplot(131)
        ax1.scatter(sample_points[:, 0], sample_points[:, 1], 
                   c='lightblue', s=0.1, alpha=0.3, label='Scene')
        ax1.scatter(position[0], position[1], 
                   c='red', s=200, marker='X', label='Placed Object', zorder=10)
        # Draw object bounding box
        box_size = object_size
        box_corners = np.array([
            [position[0] - box_size[0]/2, position[1] - box_size[1]/2],
            [position[0] + box_size[0]/2, position[1] - box_size[1]/2],
            [position[0] + box_size[0]/2, position[1] + box_size[1]/2],
            [position[0] - box_size[0]/2, position[1] + box_size[1]/2],
            [position[0] - box_size[0]/2, position[1] - box_size[1]/2]
        ])
        ax1.plot(box_corners[:, 0], box_corners[:, 1], 'r--', linewidth=2, label='Object Bounds')
        ax1.set_xlabel('X (m)')
        ax1.set_ylabel('Y (m)')
        ax1.set_title('Top View (XY)')
        ax1.legend()
        ax1.grid(True, alpha=0.3)
        ax1.set_aspect('equal', adjustable='box')
        
        # Side view (XZ plane)
        ax2 = fig.add_subplot(132)
        ax2.scatter(sample_points[:, 0], sample_points[:, 2], 
                   c='lightblue', s=0.1, alpha=0.3, label='Scene')
        ax2.scatter(position[0], position[2], 
                   c='red', s=200, marker='X', label='Placed Object', zorder=10)
        # Draw object bounding box
        box_corners = np.array([
            [position[0] - box_size[0]/2, position[2] - box_size[2]/2],
            [position[0] + box_size[0]/2, position[2] - box_size[2]/2],
            [position[0] + box_size[0]/2, position[2] + box_size[2]/2],
            [position[0] - box_size[0]/2, position[2] + box_size[2]/2],
            [position[0] - box_size[0]/2, position[2] - box_size[2]/2]
        ])
        ax2.plot(box_corners[:, 0], box_corners[:, 1], 'r--', linewidth=2, label='Object Bounds')
        ax2.set_xlabel('X (m)')
        ax2.set_ylabel('Z (m)')
        ax2.set_title('Side View (XZ)')
        ax2.legend()
        ax2.grid(True, alpha=0.3)
        ax2.set_aspect('equal', adjustable='box')
        
        # 3D view
        ax3 = fig.add_subplot(133, projection='3d')
        ax3.scatter(sample_points[:, 0], sample_points[:, 1], sample_points[:, 2],
                   c='lightblue', s=0.1, alpha=0.2, label='Scene')
        ax3.scatter(position[0], position[1], position[2],
                   c='red', s=200, marker='X', label='Placed Object')
        # Draw bounding box
        from mpl_toolkits.mplot3d.art3d import Poly3DCollection
        box_center = position
        box_half = box_size / 2
        box_vertices = np.array([
            [box_center[0] - box_half[0], box_center[1] - box_half[1], box_center[2] - box_half[2]],
            [box_center[0] + box_half[0], box_center[1] - box_half[1], box_center[2] - box_half[2]],
            [box_center[0] + box_half[0], box_center[1] + box_half[1], box_center[2] - box_half[2]],
            [box_center[0] - box_half[0], box_center[1] + box_half[1], box_center[2] - box_half[2]],
            [box_center[0] - box_half[0], box_center[1] - box_half[1], box_center[2] + box_half[2]],
            [box_center[0] + box_half[0], box_center[1] - box_half[1], box_center[2] + box_half[2]],
            [box_center[0] + box_half[0], box_center[1] + box_half[1], box_center[2] + box_half[2]],
            [box_center[0] - box_half[0], box_center[1] + box_half[1], box_center[2] + box_half[2]],
        ])
        # Draw box edges
        edges = [
            [0, 1], [1, 2], [2, 3], [3, 0],  # bottom
            [4, 5], [5, 6], [6, 7], [7, 4],  # top
            [0, 4], [1, 5], [2, 6], [3, 7]   # vertical
        ]
        for edge in edges:
            ax3.plot3D(*zip(box_vertices[edge[0]], box_vertices[edge[1]]), 'r--', linewidth=2)
        ax3.set_xlabel('X (m)')
        ax3.set_ylabel('Y (m)')
        ax3.set_zlabel('Z (m)')
        ax3.set_title('3D View')
        ax3.legend()
        
        plt.tight_layout()
        viz_file = output_dir / "placement_visualization.png"
        plt.savefig(viz_file, dpi=150, bbox_inches='tight')
        print(f"시각화 저장: {viz_file}")
        plt.close()
        
    except ImportError:
        print("matplotlib이 설치되지 않아 시각화를 건너뜁니다.")
    except Exception as e:
        print(f"시각화 생성 중 오류: {e}")


def export_scene(args, background_splat, object_splats):
    """Export merged scene"""
    print(f"\n=== Exporting Scene ===")
    print(f"Output: {args.output}")

    # Compose scene
    composer = SceneComposer(background_splat)

    for i, obj_splat in enumerate(object_splats):
        composer.add_object(obj_splat, metadata={'label': f'object_{i}'})

    # Export
    composer.export(args.output, ascii=args.ascii)

    print(f"Scene exported successfully!")
    print(f"\n💡 파일을 열 수 없다면:")
    print(f"   - Gaussian Splat 뷰어 사용: https://antimatter15.com/splat/")
    print(f"   - 또는 --ascii 옵션으로 다시 저장해보세요")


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
    parser.add_argument('--object-scale', type=float, default=2.0,
                       help='Target object size (max dimension in meters, default: 2.0)')
    parser.add_argument('--object-density', type=int, default=10000,
                       help='Points per cubic meter for object (default: 10000, higher = more visible)')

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
    parser.add_argument('--ascii', action='store_true',
                       help='Save PLY file in ASCII format (default: binary, ASCII is more compatible but larger)')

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
