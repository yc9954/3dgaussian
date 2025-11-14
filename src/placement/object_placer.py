"""
Object Placement Module
Load 3D objects and place them in the scene
"""

import numpy as np
import trimesh
import open3d as o3d
from pathlib import Path
from scipy.spatial.transform import Rotation


class Object3D:
    """3D Object container"""

    def __init__(self, mesh=None, point_cloud=None):
        """
        Initialize 3D object

        Args:
            mesh: Trimesh object
            point_cloud: Open3D PointCloud
        """
        self.mesh = mesh
        self.point_cloud = point_cloud

    @property
    def bounds(self):
        """Get bounding box"""
        if self.mesh is not None:
            return self.mesh.bounds
        elif self.point_cloud is not None:
            bbox = self.point_cloud.get_axis_aligned_bounding_box()
            return np.array([bbox.min_bound, bbox.max_bound])
        return None

    @property
    def size(self):
        """Get object size"""
        bounds = self.bounds
        if bounds is not None:
            return bounds[1] - bounds[0]
        return None

    @property
    def center(self):
        """Get object center"""
        bounds = self.bounds
        if bounds is not None:
            return (bounds[0] + bounds[1]) / 2
        return None

    def transform(self, translation, rotation=None, scale=None):
        """
        Apply transformation to object

        Args:
            translation: [x, y, z] translation
            rotation: Rotation object or None
            scale: Scale factor or [sx, sy, sz]
        """
        # Build transformation matrix
        transform_matrix = np.eye(4)

        # Scale
        if scale is not None:
            if isinstance(scale, (int, float)):
                scale = np.array([scale, scale, scale])
            scale_matrix = np.eye(4)
            scale_matrix[:3, :3] = np.diag(scale)
            transform_matrix = scale_matrix @ transform_matrix

        # Rotation
        if rotation is not None:
            rot_matrix = np.eye(4)
            rot_matrix[:3, :3] = rotation.as_matrix()
            transform_matrix = rot_matrix @ transform_matrix

        # Translation
        transform_matrix[:3, 3] = translation

        # Apply to mesh
        if self.mesh is not None:
            self.mesh.apply_transform(transform_matrix)

        # Apply to point cloud
        if self.point_cloud is not None:
            self.point_cloud.transform(transform_matrix)

    def to_point_cloud(self, n_points=10000):
        """
        Convert to point cloud

        Args:
            n_points: Number of points to sample

        Returns:
            Open3D PointCloud
        """
        if self.point_cloud is not None:
            return self.point_cloud

        if self.mesh is not None:
            # Sample points from mesh
            points, face_indices = trimesh.sample.sample_surface(self.mesh, n_points)

            # Get colors if available
            if self.mesh.visual.kind == 'vertex':
                colors = self.mesh.visual.vertex_colors[:, :3] / 255.0
            elif self.mesh.visual.kind == 'face':
                colors = self.mesh.visual.face_colors[face_indices, :3] / 255.0
            else:
                colors = np.ones((n_points, 3)) * 0.5

            # Create point cloud
            pcd = o3d.geometry.PointCloud()
            pcd.points = o3d.utility.Vector3dVector(points)
            pcd.colors = o3d.utility.Vector3dVector(colors)

            return pcd

        return None


class ObjectLoader:
    """Load 3D objects from various formats"""

    @staticmethod
    def load(file_path):
        """
        Load 3D object from file

        Args:
            file_path: Path to .glb, .obj, .ply, or .stl file

        Returns:
            Object3D instance
        """
        file_path = Path(file_path)

        if not file_path.exists():
            raise FileNotFoundError(f"File not found: {file_path}")

        ext = file_path.suffix.lower()

        if ext in ['.glb', '.obj', '.stl']:
            return ObjectLoader._load_mesh(file_path)
        elif ext == '.ply':
            # Try loading as mesh first, then as point cloud
            try:
                return ObjectLoader._load_mesh(file_path)
            except:
                return ObjectLoader._load_point_cloud(file_path)
        else:
            raise ValueError(f"Unsupported file format: {ext}")

    @staticmethod
    def _load_mesh(file_path):
        """Load mesh file"""
        mesh = trimesh.load(str(file_path), force='mesh')

        # Merge multiple meshes if needed
        if isinstance(mesh, trimesh.Scene):
            mesh = trimesh.util.concatenate(mesh.dump())

        print(f"Loaded mesh: {len(mesh.vertices)} vertices, {len(mesh.faces)} faces")
        return Object3D(mesh=mesh)

    @staticmethod
    def _load_point_cloud(file_path):
        """Load point cloud file"""
        pcd = o3d.io.read_point_cloud(str(file_path))
        print(f"Loaded point cloud: {len(pcd.points)} points")
        return Object3D(point_cloud=pcd)


class ObjectPlacer:
    """Place 3D objects in the scene"""

    def __init__(self, occupancy_grid):
        """
        Initialize object placer

        Args:
            occupancy_grid: OccupancyGrid object
        """
        self.grid = occupancy_grid

    def normalize_object_size(self, obj, target_size):
        """
        Normalize object to target size

        Args:
            obj: Object3D instance
            target_size: Target maximum dimension or [sx, sy, sz]

        Returns:
            Scale factor applied
        """
        current_size = obj.size

        if isinstance(target_size, (int, float)):
            # Scale to fit in target_size box
            max_dim = np.max(current_size)
            scale = target_size / max_dim
        else:
            # Scale to fit target dimensions
            scale = np.min(np.array(target_size) / current_size)

        # Apply scale (centered at origin first)
        obj.transform(translation=-obj.center)
        obj.transform(translation=np.zeros(3), scale=scale)

        print(f"Normalized object: scale={scale:.3f}, new_size={obj.size}")
        return scale

    def place_object(self, obj, position, rotation=None, on_floor=True):
        """
        Place object at position

        Args:
            obj: Object3D instance
            position: [x, y, z] target position
            rotation: Optional rotation (Rotation object or euler angles)
            on_floor: If True, align object bottom to floor

        Returns:
            Transformed Object3D
        """
        # Handle rotation
        if rotation is not None and not isinstance(rotation, Rotation):
            rotation = Rotation.from_euler('xyz', rotation)

        # If on_floor, adjust position to place bottom at target z
        if on_floor:
            z_offset = obj.size[2] / 2  # Offset to place bottom at position
            position = position + np.array([0, 0, z_offset])

        # Apply transformation
        obj.transform(translation=position, rotation=rotation)

        print(f"Placed object at {position}")
        return obj

    def auto_place_object(self, obj, target_size=None, n_candidates=5, constraints=None):
        """
        Automatically find and place object in empty space

        Args:
            obj: Object3D instance
            target_size: Optional target size for normalization
            n_candidates: Number of candidate positions to evaluate
            constraints: Placement constraints

        Returns:
            Tuple of (placed_object, placement_info)
        """
        # Normalize size if requested
        if target_size is not None:
            self.normalize_object_size(obj, target_size)

        object_size = obj.size

        # Find placement candidates
        from .occupancy_grid import EmptySpaceFinder
        finder = EmptySpaceFinder(self.grid)

        candidates = finder.find_placement_positions(
            object_size=object_size,
            n_positions=n_candidates,
            constraints=constraints
        )

        if len(candidates) == 0:
            raise RuntimeError("No suitable placement position found")

        # Select best candidate
        best_candidate = candidates[0]
        position = best_candidate['position']

        # Place object
        self.place_object(obj, position, on_floor=True)

        placement_info = {
            'position': position,
            'score': best_candidate['score'],
            'region': best_candidate['region'],
            'all_candidates': candidates
        }

        print(f"Auto-placed object at {position} (score: {best_candidate['score']:.2f})")
        return obj, placement_info

    def object_to_splat(self, obj, density=1000):
        """
        Convert 3D object to Gaussian Splat representation

        Args:
            obj: Object3D instance
            density: Points per cubic meter

        Returns:
            GaussianSplat object
        """
        from ..loaders.splat_loader import GaussianSplat

        # Convert to point cloud
        pcd = obj.to_point_cloud(n_points=int(density * np.prod(obj.size)))

        # Create Gaussian splat
        splat = GaussianSplat()
        splat.xyz = np.asarray(pcd.points).astype(np.float32)
        splat.rgb = np.asarray(pcd.colors).astype(np.float32)

        # Initialize opacity
        splat.opacity = np.ones(len(splat.xyz), dtype=np.float32)

        # Initialize scale (small, uniform)
        avg_spacing = np.mean([
            np.percentile(np.linalg.norm(splat.xyz[1:] - splat.xyz[:-1], axis=1), 50)
        ])
        splat.scale = np.ones((len(splat.xyz), 3), dtype=np.float32) * avg_spacing * 0.5

        # Initialize rotation (identity quaternion)
        splat.rotation = np.zeros((len(splat.xyz), 4), dtype=np.float32)
        splat.rotation[:, 0] = 1.0  # w component

        print(f"Converted object to splat: {len(splat)} points")
        return splat
