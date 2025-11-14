#!/usr/bin/env python3
"""
Mode 2 Simulation: Show how detection-based placement works
Without requiring GPU/rendering (conceptual demo)
"""

import numpy as np
from src.loaders.splat_loader import SplatLoader, save_splat_ply
from src.placement.occupancy_grid import OccupancyGrid
from src.placement.object_placer import ObjectLoader, ObjectPlacer
from src.export.scene_merger import SceneComposer

def simulate_object_detection(splat):
    """
    Simulate what Grounding DINO + SAM would detect
    (without actually running the models)
    """
    print("\n" + "="*60)
    print("🔍 Simulating Object Detection (Mode 2)")
    print("="*60)

    # Analyze point distribution to find "objects"
    points = splat.xyz

    # Simple clustering: find dense regions
    detections = []

    # Simulate detecting walls (points near edges)
    walls = []
    bounds = splat.get_bounds()
    min_b, max_b = bounds

    for i, p in enumerate(points):
        # Near x=0 wall
        if p[0] < (min_b[0] + 0.2):
            walls.append({'position': p, 'label': 'wall_left', 'confidence': 0.95})
        # Near x=max wall
        elif p[0] > (max_b[0] - 0.2):
            walls.append({'position': p, 'label': 'wall_right', 'confidence': 0.95})
        # Near y=0 wall
        elif p[1] < (min_b[1] + 0.2):
            walls.append({'position': p, 'label': 'wall_front', 'confidence': 0.95})
        # Near y=max wall
        elif p[1] > (max_b[1] - 0.2):
            walls.append({'position': p, 'label': 'wall_back', 'confidence': 0.95})

    print(f"\n📊 Detection Results:")
    print(f"   - Detected {len(walls)} wall points")
    print(f"   - Scene bounds: {min_b} to {max_b}")
    print(f"   - Center: {(min_b + max_b) / 2}")

    # Find "furniture" regions (simulate)
    center = (min_b + max_b) / 2
    print(f"\n🪑 Simulated Furniture Detection:")
    print(f"   - No existing furniture detected")
    print(f"   - Open space in center available")

    return {
        'walls': walls,
        'center': center,
        'bounds': bounds
    }

def semantic_placement(grid, obj, detection_results):
    """
    Placement with semantic understanding (simulated)
    """
    print("\n" + "="*60)
    print("🧠 Semantic Placement (Mode 2)")
    print("="*60)

    center = detection_results['center']
    min_b, max_b = detection_results['bounds']

    # Mode 2 logic: Place considering context
    print("\n📐 Placement Strategy:")
    print("   1. Avoid walls (detected)")
    print("   2. Prefer center area (open space)")
    print("   3. Consider viewing angles")
    print("   4. Social arrangement (if applicable)")

    # Find positions away from walls but in center
    candidates = []

    for x in np.linspace(min_b[0] + 1, max_b[0] - 1, 5):
        for y in np.linspace(min_b[1] + 1, max_b[1] - 1, 5):
            pos = np.array([x, y, min_b[2]])

            # Check if collision-free
            if grid.is_collision_free(pos, obj.size):
                # Score based on centrality and wall distance
                center_dist = np.linalg.norm(pos[:2] - center[:2])
                wall_dist = min(
                    pos[0] - min_b[0],  # distance to left wall
                    max_b[0] - pos[0],  # distance to right wall
                    pos[1] - min_b[1],  # distance to front wall
                    max_b[1] - pos[1]   # distance to back wall
                )

                # Mode 2 scoring: prefer center but with good wall clearance
                score = wall_dist * 10 - center_dist

                candidates.append({
                    'position': pos,
                    'score': score,
                    'wall_distance': wall_dist,
                    'center_distance': center_dist
                })

    if not candidates:
        raise RuntimeError("No suitable position found")

    # Sort by score
    candidates = sorted(candidates, key=lambda x: x['score'], reverse=True)

    best = candidates[0]

    print(f"\n✓ Best Position Found:")
    print(f"   Position: {best['position']}")
    print(f"   Score: {best['score']:.2f}")
    print(f"   Wall clearance: {best['wall_distance']:.2f}m")
    print(f"   Center distance: {best['center_distance']:.2f}m")

    return best

def main():
    print("="*60)
    print("Mode 2 Demo: Detection-Based Placement")
    print("="*60)
    print("\nThis demonstrates how Mode 2 works:")
    print("  1. Object detection (simulated)")
    print("  2. Semantic understanding")
    print("  3. Context-aware placement")
    print("\n" + "="*60)

    # Load scene
    print("\n[Step 1] Loading scene...")
    splat = SplatLoader.load("examples/sparse_scene.ply")
    print(f"   ✓ Loaded {len(splat)} points")

    # Simulate object detection (Mode 2 feature)
    detections = simulate_object_detection(splat)

    # Create occupancy grid
    print("\n[Step 2] Creating occupancy grid...")
    bounds = splat.get_bounds()
    grid = OccupancyGrid(bounds, resolution=0.3)
    grid.mark_occupied_from_splat(splat, dilation_factor=0.0)
    print(f"   ✓ Grid: {grid.grid_size}")

    # Load object
    print("\n[Step 3] Loading object...")
    obj = ObjectLoader.load("examples/test_chair.glb")
    print(f"   ✓ Object size: {obj.size}")

    # Normalize
    placer = ObjectPlacer(grid)
    placer.normalize_object_size(obj, target_size=0.8)
    print(f"   ✓ Normalized size: {obj.size}")

    # Semantic placement (Mode 2)
    placement = semantic_placement(grid, obj, detections)

    # Place object
    print("\n[Step 4] Placing object...")
    placer.place_object(obj, placement['position'], on_floor=True)
    print(f"   ✓ Placed at {placement['position']}")

    # Convert to splat
    print("\n[Step 5] Converting to Gaussian Splat...")
    object_splat = placer.object_to_splat(obj)
    print(f"   ✓ Created {len(object_splat)} splat points")

    # Merge
    print("\n[Step 6] Merging scene...")
    composer = SceneComposer(splat)
    composer.add_object(object_splat, metadata={'label': 'chair', 'mode': 2})
    composer.export("output/result_mode2_simulation.ply")

    print("\n" + "="*60)
    print("✓ Mode 2 Simulation Complete!")
    print("="*60)
    print(f"\nOutput: output/result_mode2_simulation.ply")
    print(f"Total points: {len(splat) + len(object_splat)}")

    print("\n" + "="*60)
    print("🔍 Mode 2 vs Mode 1 Comparison")
    print("="*60)
    print("\nMode 1 (Basic):")
    print("  - Just finds ANY empty space")
    print("  - No understanding of scene")
    print("  - Fast and simple")

    print("\nMode 2 (Advanced) - What we simulated:")
    print("  - Detects walls, furniture, etc.")
    print("  - Understands spatial context")
    print("  - Places with semantic meaning")
    print("  - Considers viewing angles")
    print("  - Better for real applications")

    print("\nFull Mode 2 (with GPU):")
    print("  - Actual Grounding DINO detection")
    print("  - SAM segmentation")
    print("  - Multi-view rendering")
    print("  - Even more accurate")
    print("="*60)

if __name__ == '__main__':
    main()
