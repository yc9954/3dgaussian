"""
Occupancy Grid Module
Create 3D occupancy grid and find empty spaces
"""

import numpy as np
try:
    import open3d as o3d
    OPEN3D_AVAILABLE = True
except ImportError:
    OPEN3D_AVAILABLE = False
    o3d = None
from scipy.ndimage import binary_dilation, binary_erosion
from sklearn.cluster import DBSCAN


class OccupancyGrid:
    """3D Occupancy Grid for collision detection"""

    def __init__(self, bounds, resolution=0.1):
        """
        Initialize occupancy grid

        Args:
            bounds: Tuple of (min_bound, max_bound), each [x, y, z]
            resolution: Grid cell size
        """
        self.min_bound = np.array(bounds[0])
        self.max_bound = np.array(bounds[1])
        self.resolution = resolution

        # Compute grid dimensions
        self.grid_size = np.ceil((self.max_bound - self.min_bound) / resolution).astype(int)
        self.grid = np.zeros(self.grid_size, dtype=bool)

        print(f"Created occupancy grid: {self.grid_size} @ {resolution}m resolution")

    def world_to_grid(self, points):
        """
        Convert world coordinates to grid indices

        Args:
            points: [N, 3] array of world coordinates

        Returns:
            [N, 3] array of grid indices
        """
        grid_coords = (points - self.min_bound) / self.resolution
        return np.floor(grid_coords).astype(int)

    def grid_to_world(self, indices):
        """
        Convert grid indices to world coordinates

        Args:
            indices: [N, 3] array of grid indices

        Returns:
            [N, 3] array of world coordinates (cell centers)
        """
        world_coords = indices * self.resolution + self.min_bound + self.resolution / 2
        return world_coords

    def mark_occupied(self, points, radius=None):
        """
        Mark cells as occupied

        Args:
            points: [N, 3] array of world coordinates
            radius: Optional radius for each point (for dilation)
        """
        grid_coords = self.world_to_grid(points)

        # Clip to grid bounds
        grid_coords = np.clip(grid_coords, 0, self.grid_size - 1)

        # Mark occupied
        self.grid[grid_coords[:, 0], grid_coords[:, 1], grid_coords[:, 2]] = True

        # Apply dilation if radius specified
        if radius is not None:
            dilation_cells = int(np.ceil(radius / self.resolution))
            if dilation_cells > 0:
                self.grid = binary_dilation(self.grid, iterations=dilation_cells)

    def mark_occupied_from_splat(self, splat, dilation_factor=1.5):
        """
        Mark cells occupied by Gaussian splat

        Args:
            splat: GaussianSplat object
            dilation_factor: Factor to dilate occupied regions
        """
        # Mark splat positions as occupied
        self.mark_occupied(splat.xyz)

        # If scale information is available, use it for better occupancy
        if splat.scale is not None:
            # Mark additional cells based on splat scale
            max_scale = np.max(splat.scale, axis=1)
            for i, (pos, scale) in enumerate(zip(splat.xyz, max_scale)):
                radius = scale * dilation_factor
                self.mark_occupied(pos.reshape(1, 3), radius=radius)

        print(f"Marked {np.sum(self.grid)} occupied cells")

    def find_empty_regions(self, min_volume=0.01):
        """
        Find empty regions in the grid

        Args:
            min_volume: Minimum volume (in cubic meters) for a region

        Returns:
            List of empty region centers and sizes
        """
        # Get empty cells
        empty_grid = ~self.grid

        # Find connected components
        from scipy.ndimage import label
        labeled, n_components = label(empty_grid)

        regions = []
        min_cells = int(min_volume / (self.resolution ** 3))

        for i in range(1, n_components + 1):
            mask = labeled == i
            cell_count = np.sum(mask)

            if cell_count < min_cells:
                continue

            # Get indices of cells in this region
            indices = np.argwhere(mask)

            # Compute center and size
            center_idx = np.mean(indices, axis=0)
            size_idx = np.max(indices, axis=0) - np.min(indices, axis=0)

            center_world = self.grid_to_world(center_idx.reshape(1, 3))[0]
            size_world = size_idx * self.resolution

            regions.append({
                'center': center_world,
                'size': size_world,
                'volume': cell_count * (self.resolution ** 3),
                'cells': cell_count
            })

        # Sort by volume (largest first)
        regions = sorted(regions, key=lambda x: x['volume'], reverse=True)

        print(f"Found {len(regions)} empty regions")
        return regions

    def is_collision_free(self, position, object_size, allow_height_overflow=True):
        """
        Check if a position is collision-free for an object of given size

        Args:
            position: [x, y, z] world coordinates
            object_size: [sx, sy, sz] object size
            allow_height_overflow: If True, allow object to extend above grid bounds

        Returns:
            True if collision-free
        """
        # Convert to grid coordinates
        grid_pos = self.world_to_grid(position.reshape(1, 3))[0]
        grid_size = np.ceil(object_size / self.resolution).astype(int)

        # Check bounding box
        min_idx = grid_pos - grid_size // 2
        max_idx = grid_pos + grid_size // 2

        # Clip to grid bounds (X, Y always, Z conditionally)
        min_idx = np.maximum(min_idx, 0)
        if allow_height_overflow:
            # Allow Z to extend above grid (for tall objects)
            max_idx_xy = np.minimum(max_idx[:2], self.grid_size[:2] - 1)
            max_idx_z = max_idx[2]  # Don't clip Z
            max_idx = np.concatenate([max_idx_xy, [max_idx_z]])
        else:
            max_idx = np.minimum(max_idx, self.grid_size - 1)

        # Check if region is valid (not empty) - only check X, Y
        if np.any(max_idx[:2] <= min_idx[:2]):
            return False

        # Check if any cells are occupied (only check within grid bounds)
        z_max_check = min(max_idx[2] + 1, self.grid_size[2])
        if z_max_check > min_idx[2]:
            region = self.grid[
                min_idx[0]:max_idx[0]+1,
                min_idx[1]:max_idx[1]+1,
                min_idx[2]:z_max_check
            ]
            if np.any(region):
                return False

        return True

    def visualize(self):
        """Visualize the occupancy grid as a point cloud"""
        if not OPEN3D_AVAILABLE:
            print("Warning: Open3D not available. Visualization disabled.")
            print("Install Open3D with: pip install open3d")
            return None
        
        # Get occupied cells
        occupied_indices = np.argwhere(self.grid)

        if len(occupied_indices) == 0:
            print("No occupied cells to visualize")
            return None

        # Convert to world coordinates
        occupied_points = self.grid_to_world(occupied_indices)

        # Create point cloud
        pcd = o3d.geometry.PointCloud()
        pcd.points = o3d.utility.Vector3dVector(occupied_points)

        # Color occupied cells red
        colors = np.tile([1, 0, 0], (len(occupied_points), 1))
        pcd.colors = o3d.utility.Vector3dVector(colors)

        return pcd


class EmptySpaceFinder:
    """Find suitable empty spaces for object placement"""

    def __init__(self, occupancy_grid):
        """
        Initialize empty space finder

        Args:
            occupancy_grid: OccupancyGrid object
        """
        self.grid = occupancy_grid

    def find_placement_positions(self, object_size, n_positions=5, constraints=None):
        """
        Find suitable positions to place an object

        Args:
            object_size: [sx, sy, sz] size of object to place
            n_positions: Number of candidate positions to return
            constraints: Optional dict with placement constraints
                - 'min_height': Minimum z coordinate
                - 'max_height': Maximum z coordinate
                - 'preferred_regions': List of preferred region centers

        Returns:
            List of candidate positions with scores
        """
        # Find empty regions (relaxed volume requirement)
        min_volume = max(np.prod(object_size) * 1.5, 0.01)  # At least 0.01 m³
        regions = self.grid.find_empty_regions(min_volume=min_volume)

        if len(regions) == 0:
            print(f"Warning: No empty regions found (min_volume={min_volume:.3f} m³)")
            return []

        candidates = []
        samples_per_region = max(3, n_positions // len(regions) + 1)

        for region in regions:
            center = region['center']
            region_size = region['size']
            
            # Check if object fits in region (with some tolerance)
            # Allow object to be slightly larger than region, especially in height
            fits_horizontally = (object_size[0] <= region_size[0] * 1.2 and 
                                object_size[1] <= region_size[1] * 1.2)
            fits_vertically = object_size[2] <= region_size[2] * 2.0  # Allow 2x height
            
            if not fits_horizontally:
                print(f"Warning: Object too large for region horizontally (obj: {object_size[:2]}, region: {region_size[:2]})")
                continue
            
            # Sample multiple positions within the region
            # Generate positions in a grid pattern within the region
            n_samples = min(samples_per_region, int(np.prod(region_size[:2] / object_size[:2])))
            n_samples = max(1, n_samples)  # At least try the center
            
            for i in range(n_samples):
                if i == 0:
                    # Always try the center first
                    test_position = center.copy()
                else:
                    # Sample random position within region bounds (X, Y only)
                    offset_xy = (np.random.random(2) - 0.5) * region_size[:2] * 0.8
                    offset_z = 0  # Keep Z at center
                    offset = np.concatenate([offset_xy, [offset_z]])
                    test_position = center + offset
                    # Clamp to region bounds (X, Y only)
                    region_min = center - region_size / 2
                    region_max = center + region_size / 2
                    test_position[:2] = np.clip(test_position[:2], region_min[:2], region_max[:2])
                    # For Z, place at bottom of region if object is tall
                    if object_size[2] > region_size[2]:
                        test_position[2] = region_min[2] + object_size[2] / 2  # Place bottom at region floor

                # Apply constraints
                if constraints:
                    if 'min_height' in constraints and test_position[2] < constraints['min_height']:
                        continue
                    if 'max_height' in constraints and test_position[2] > constraints['max_height']:
                        continue

                # Check if object fits (allow height overflow)
                if not self.grid.is_collision_free(test_position, object_size, allow_height_overflow=True):
                    continue

                # Compute score
                score = self._compute_placement_score(test_position, region, object_size, constraints)

                candidates.append({
                    'position': test_position,
                    'region': region,
                    'score': score
                })

        # Sort by score (highest first)
        candidates = sorted(candidates, key=lambda x: x['score'], reverse=True)

        # Return top N candidates
        result = candidates[:n_positions]
        print(f"Found {len(result)} placement candidates from {len(regions)} regions")
        if len(result) == 0 and len(regions) > 0:
            print(f"Debug: Tried {samples_per_region} positions per region, but all failed collision check")
            print(f"Debug: Object size: {object_size}, Region sizes: {[r['size'] for r in regions[:3]]}")
        return result

    def _compute_placement_score(self, position, region, object_size, constraints):
        """
        Compute placement score for a position

        Args:
            position: Candidate position
            region: Empty region info
            object_size: Object size
            constraints: Placement constraints

        Returns:
            Score (higher is better)
        """
        score = 0.0

        # Prefer larger regions
        score += region['volume'] * 10

        # Prefer positions at reasonable height (not too high, not too low)
        height_range = self.grid.max_bound[2] - self.grid.min_bound[2]
        relative_height = (position[2] - self.grid.min_bound[2]) / height_range
        height_score = 1.0 - abs(relative_height - 0.3)  # Prefer lower positions
        score += height_score * 5

        # If preferred regions specified, prefer positions near them
        if constraints and 'preferred_regions' in constraints:
            for preferred in constraints['preferred_regions']:
                dist = np.linalg.norm(position - preferred)
                score += 1.0 / (1.0 + dist)

        return score

    def find_floor_positions(self, object_size, n_positions=5, floor_threshold=0.1):
        """
        Find positions on the floor for placing objects

        Args:
            object_size: Object size
            n_positions: Number of positions to find
            floor_threshold: Height threshold for floor detection

        Returns:
            List of floor positions
        """
        # Find lowest occupied Z level (floor)
        occupied_indices = np.argwhere(self.grid.grid)
        if len(occupied_indices) == 0:
            return []

        occupied_world = self.grid.grid_to_world(occupied_indices)
        floor_z = np.min(occupied_world[:, 2])

        # Find empty positions near floor
        constraints = {
            'min_height': floor_z,
            'max_height': floor_z + floor_threshold + object_size[2]
        }

        return self.find_placement_positions(object_size, n_positions, constraints)
