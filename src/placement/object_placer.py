"""
Object Placement Module
Load 3D objects and place them in the scene
"""

import numpy as np
import trimesh
try:
    import open3d as o3d
    OPEN3D_AVAILABLE = True
except ImportError:
    OPEN3D_AVAILABLE = False
    o3d = None
from pathlib import Path
from scipy.spatial.transform import Rotation
from scipy.spatial import cKDTree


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
            if not OPEN3D_AVAILABLE:
                # Fallback: compute bounds from points
                points = np.asarray(self.point_cloud.points)
                return np.array([np.min(points, axis=0), np.max(points, axis=0)])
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
            if OPEN3D_AVAILABLE:
                self.point_cloud.transform(transform_matrix)
            else:
                # Fallback: manually transform points
                points = np.asarray(self.point_cloud.points)
                points_homogeneous = np.hstack([points, np.ones((len(points), 1))])
                points_transformed = (transform_matrix @ points_homogeneous.T).T[:, :3]
                # Note: This won't work if point_cloud is an Open3D object
                # But if open3d is not available, point_cloud should be None or a numpy array
                pass

    def to_point_cloud(self, n_points=10000):
        """
        Convert to point cloud

        Args:
            n_points: Number of points to sample

        Returns:
            Open3D PointCloud or dict with points/colors if Open3D unavailable
        """
        if not OPEN3D_AVAILABLE:
            # Fallback: return dict with numpy arrays
            if self.point_cloud is not None:
                if isinstance(self.point_cloud, dict):
                    return self.point_cloud
                # If it's an Open3D object but open3d not available, we can't use it
                raise ImportError("Open3D required but not available")
            
            if self.mesh is not None:
                # Sample points from mesh
                points, face_indices = trimesh.sample.sample_surface(self.mesh, n_points)
                
                # Get colors from mesh - preserve original colors
                colors = None
                if hasattr(self.mesh, 'visual'):
                    if self.mesh.visual.kind == 'vertex' and hasattr(self.mesh.visual, 'vertex_colors'):
                        vertex_colors = self.mesh.visual.vertex_colors
                        if vertex_colors is not None and len(vertex_colors) > 0:
                            if vertex_colors.shape[1] >= 3:
                                colors = vertex_colors[:, :3] / 255.0
                    elif self.mesh.visual.kind == 'face' and hasattr(self.mesh.visual, 'face_colors') and face_indices is not None:
                        face_colors = self.mesh.visual.face_colors
                        if face_colors is not None and len(face_colors) > 0:
                            if face_colors.shape[1] >= 3:
                                colors = face_colors[face_indices, :3] / 255.0
                
                # Fallback to material color or default
                if colors is None:
                    if hasattr(self.mesh, 'visual') and hasattr(self.mesh.visual, 'material'):
                        material = self.mesh.visual.material
                        if hasattr(material, 'main_color'):
                            mat_color = np.array(material.main_color[:3]) / 255.0
                        elif hasattr(material, 'diffuse'):
                            mat_color = np.array(material.diffuse[:3])
                        else:
                            mat_color = np.array([0.7, 0.7, 0.7])
                        colors = np.tile(mat_color, (n_points, 1))
                    else:
                        colors = np.ones((n_points, 3)) * 0.7
                
                return {'points': points, 'colors': colors}
            
            return None
        
        if self.point_cloud is not None:
            return self.point_cloud

        if self.mesh is not None:
            # Sample points from mesh
            points, face_indices = trimesh.sample.sample_surface(self.mesh, n_points)

            # Get colors from mesh - preserve original colors
            colors = None
            if hasattr(self.mesh, 'visual'):
                if self.mesh.visual.kind == 'vertex' and hasattr(self.mesh.visual, 'vertex_colors'):
                    vertex_colors = self.mesh.visual.vertex_colors
                    if vertex_colors is not None and len(vertex_colors) > 0:
                        if vertex_colors.shape[1] >= 3:
                            colors = vertex_colors[:, :3] / 255.0
                elif self.mesh.visual.kind == 'face' and hasattr(self.mesh.visual, 'face_colors') and face_indices is not None:
                    face_colors = self.mesh.visual.face_colors
                    if face_colors is not None and len(face_colors) > 0:
                        if face_colors.shape[1] >= 3:
                            colors = face_colors[face_indices, :3] / 255.0
            
            # Fallback to material color or default
            if colors is None:
                if hasattr(self.mesh, 'visual') and hasattr(self.mesh.visual, 'material'):
                    material = self.mesh.visual.material
                    if hasattr(material, 'main_color'):
                        mat_color = np.array(material.main_color[:3]) / 255.0
                    elif hasattr(material, 'diffuse'):
                        mat_color = np.array(material.diffuse[:3])
                    else:
                        mat_color = np.array([0.7, 0.7, 0.7])
                    colors = np.tile(mat_color, (n_points, 1))
                else:
                    colors = np.ones((n_points, 3)) * 0.7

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
        """Load mesh file with textures"""
        # For GLB/GLTF files, preserve materials and textures
        if file_path.suffix.lower() in ['.glb', '.gltf']:
            # Load as scene to preserve materials
            scene = trimesh.load(str(file_path), force='scene')
            
            # Merge meshes but try to preserve visual information
            meshes = []
            for node_name in scene.graph.nodes_geometry:
                transform, geometry_name = scene.graph[node_name]
                geometry = scene.geometry[geometry_name]
                if isinstance(geometry, trimesh.Trimesh):
                    meshes.append(geometry)
            
            if len(meshes) == 1:
                mesh = meshes[0]
            elif len(meshes) > 1:
                # Try to merge while preserving visual info
                mesh = trimesh.util.concatenate(meshes)
            else:
                raise ValueError(f"No meshes found in {file_path}")
        else:
            mesh = trimesh.load(str(file_path), force='mesh')
            # Merge multiple meshes if needed
            if isinstance(mesh, trimesh.Scene):
                mesh = trimesh.util.concatenate(mesh.dump())

        print(f"Loaded mesh: {len(mesh.vertices)} vertices, {len(mesh.faces)} faces")
        
        # Debug: Check if visual information exists
        if hasattr(mesh, 'visual'):
            print(f"  Visual info: kind={mesh.visual.kind}")
            if hasattr(mesh.visual, 'material') and mesh.visual.material is not None:
                print(f"  Material: {type(mesh.visual.material)}")
                if hasattr(mesh.visual.material, 'image'):
                    print(f"  Texture image found: {type(mesh.visual.material.image)}")
            if hasattr(mesh.visual, 'uv') and mesh.visual.uv is not None:
                print(f"  UV coordinates: {mesh.visual.uv.shape}")
        
        return Object3D(mesh=mesh)

    @staticmethod
    def _load_point_cloud(file_path):
        """Load point cloud file"""
        if not OPEN3D_AVAILABLE:
            raise ImportError(
                "Open3D is required to load point cloud files. "
                "Install it with: pip install open3d\n"
                "Note: Open3D may not be available for Python 3.13. "
                "Consider using Python 3.11 or 3.12."
            )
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

        # Calculate points needed - use higher density for better shape representation
        volume = np.prod(obj.size)
        
        # For meshes, also sample from vertices for better shape preservation
        if obj.mesh is not None:
            # Get vertices from mesh
            vertices = obj.mesh.vertices
            n_vertices = len(vertices)
            
            # Calculate surface area for better point distribution
            if hasattr(obj.mesh, 'area') and obj.mesh.area > 0:
                # Use surface area to determine point count
                surface_area = obj.mesh.area
                # Aim for points per square meter of surface
                points_per_sqm = max(100, density // 10)  # Convert volume density to surface density
                n_surface_points = max(int(surface_area * points_per_sqm), n_vertices * 2)
            else:
                n_surface_points = max(int(density * volume), n_vertices * 5)
            
            # Sample from mesh surface
            try:
                surface_points, face_indices = trimesh.sample.sample_surface(obj.mesh, n_surface_points)
            except Exception as e:
                print(f"Warning: Surface sampling failed: {e}, using vertices")
                # Fallback to vertices if sampling fails
                surface_points = vertices
                face_indices = None
            
            # Combine vertices and surface samples for better coverage
            if len(surface_points) > n_vertices:
                # Use surface points
                points = surface_points
            else:
                # Combine vertices and surface points
                points = np.vstack([vertices, surface_points])
            
            # Get colors from mesh - try texture first, then vertex/face colors, then material
            colors = None
            
            # Try to get colors from texture (most common in GLB files)
            if hasattr(obj.mesh, 'visual') and hasattr(obj.mesh.visual, 'material'):
                material = obj.mesh.visual.material
                texture_image = None
                
                # Try different ways to get texture image
                if hasattr(material, 'image'):
                    texture_image = material.image
                elif hasattr(material, 'baseColorTexture'):
                    if hasattr(material.baseColorTexture, 'image'):
                        texture_image = material.baseColorTexture.image
                
                # If we have a texture image, sample colors from it
                if texture_image is not None:
                    try:
                        # Convert PIL image to numpy array if needed
                        if hasattr(texture_image, 'size'):
                            import PIL.Image
                            if isinstance(texture_image, PIL.Image.Image):
                                tex_array = np.array(texture_image)
                            else:
                                tex_array = np.array(texture_image)
                        else:
                            tex_array = np.array(texture_image)
                        
                        # Get UV coordinates - try multiple methods
                        point_uvs = None
                        
                        # Method 1: Use face indices to get UV from faces
                        if face_indices is not None and hasattr(obj.mesh.visual, 'uv') and obj.mesh.visual.uv is not None:
                            uv_coords = obj.mesh.visual.uv
                            if len(uv_coords) > 0:
                                # Get face vertex indices
                                face_vertex_indices = obj.mesh.faces[face_indices]  # [N, 3]
                                # Use barycentric coordinates to interpolate UV
                                # For simplicity, use first vertex UV of each face
                                point_uvs = uv_coords[face_vertex_indices[:, 0]]
                        
                        # Method 2: Use vertex UVs with nearest neighbor
                        if point_uvs is None and hasattr(obj.mesh.visual, 'uv') and obj.mesh.visual.uv is not None:
                            uv_coords = obj.mesh.visual.uv
                            if len(uv_coords) > 0 and len(uv_coords) == len(vertices):
                                vertex_tree = cKDTree(vertices)
                                _, closest_vertex_indices = vertex_tree.query(points, k=1)
                                point_uvs = uv_coords[closest_vertex_indices]
                        
                        # Sample texture at UV coordinates
                        if point_uvs is not None:
                            tex_height, tex_width = tex_array.shape[:2]
                            # Clamp UV to [0, 1] and convert to pixel coordinates
                            u_pixels = np.clip(point_uvs[:, 0] * tex_width, 0, tex_width - 1).astype(int)
                            v_pixels = np.clip((1 - point_uvs[:, 1]) * tex_height, 0, tex_height - 1).astype(int)  # Flip V
                            
                            # Sample colors from texture
                            if len(tex_array.shape) == 3:
                                if tex_array.shape[2] >= 3:
                                    colors = tex_array[v_pixels, u_pixels, :3] / 255.0
                                else:
                                    colors = np.tile(tex_array[v_pixels, u_pixels, 0:1] / 255.0, (1, 3))
                            else:
                                colors = tex_array[v_pixels, u_pixels] / 255.0
                                if len(colors.shape) == 1:
                                    colors = np.tile(colors.reshape(-1, 1), (1, 3))
                        else:
                            # No UV coordinates - use average texture color
                            if len(tex_array.shape) == 3:
                                avg_color = np.mean(tex_array.reshape(-1, tex_array.shape[2]), axis=0)[:3] / 255.0
                            else:
                                avg_color = np.array([0.7, 0.7, 0.7])
                            colors = np.tile(avg_color, (len(points), 1))
                            print(f"  Using average texture color: {avg_color}")
                    except Exception as e:
                        print(f"Warning: Could not sample texture colors: {e}")
                        colors = None
            
            # Fallback to vertex colors
            if colors is None and hasattr(obj.mesh, 'visual'):
                if obj.mesh.visual.kind == 'vertex' and hasattr(obj.mesh.visual, 'vertex_colors'):
                    vertex_colors = obj.mesh.visual.vertex_colors
                    if vertex_colors is not None and len(vertex_colors) > 0:
                        # Map surface points to nearest vertices
                        vertex_tree = cKDTree(vertices)
                        _, closest_vertex_indices = vertex_tree.query(points, k=1)
                        
                        if vertex_colors.shape[1] >= 3:
                            colors = vertex_colors[closest_vertex_indices, :3] / 255.0
                        else:
                            colors = vertex_colors[closest_vertex_indices] / 255.0
                            if colors.shape[1] < 3:
                                colors = np.pad(colors, ((0, 0), (0, 3 - colors.shape[1])), mode='constant', constant_values=0.5)
                
                elif obj.mesh.visual.kind == 'face' and hasattr(obj.mesh.visual, 'face_colors') and face_indices is not None:
                    face_colors = obj.mesh.visual.face_colors
                    if face_colors is not None and len(face_colors) > 0:
                        if face_colors.shape[1] >= 3:
                            colors = face_colors[face_indices, :3] / 255.0
                        else:
                            colors = face_colors[face_indices] / 255.0
                            if colors.shape[1] < 3:
                                colors = np.pad(colors, ((0, 0), (0, 3 - colors.shape[1])), mode='constant', constant_values=0.5)
            
            # Fallback to material color
            if colors is None and hasattr(obj.mesh, 'visual') and hasattr(obj.mesh.visual, 'material'):
                material = obj.mesh.visual.material
                if hasattr(material, 'main_color'):
                    mat_color = np.array(material.main_color[:3]) / 255.0
                elif hasattr(material, 'diffuse'):
                    mat_color = np.array(material.diffuse[:3])
                elif hasattr(material, 'baseColorFactor'):
                    # GLTF/GLB base color
                    mat_color = np.array(material.baseColorFactor[:3])
                else:
                    mat_color = np.array([0.7, 0.7, 0.7])
                colors = np.tile(mat_color, (len(points), 1))
            
            # Final fallback: use default neutral color
            if colors is None:
                colors = np.ones((len(points), 3)) * 0.7
            
            # Ensure colors are in [0, 1] range
            colors = np.clip(colors, 0, 1)
            
            # Create splat from mesh data
            splat = GaussianSplat()
            splat.xyz = points.astype(np.float32)
            splat.rgb = colors.astype(np.float32)
            
        else:
            # Fallback to point cloud method
            min_points = 5000  # Much higher minimum for better visibility
            n_points = max(int(density * volume), min_points)
            
            # Convert to point cloud
            pcd = obj.to_point_cloud(n_points=n_points)
            
            # Create Gaussian splat
            splat = GaussianSplat()
            
            # Handle both Open3D PointCloud and dict fallback
            if isinstance(pcd, dict):
                splat.xyz = pcd['points'].astype(np.float32)
                splat.rgb = pcd['colors'].astype(np.float32)
            else:
                splat.xyz = np.asarray(pcd.points).astype(np.float32)
                splat.rgb = np.asarray(pcd.colors).astype(np.float32)

        # Initialize opacity (higher for visibility)
        splat.opacity = np.ones(len(splat.xyz), dtype=np.float32) * 0.95

        # Initialize scale - use object size to determine appropriate scale
        if len(splat.xyz) > 1:
            # Calculate average spacing between points
            if len(splat.xyz) > 100:
                # Sample distances for efficiency
                sample_indices = np.random.choice(len(splat.xyz) - 1, min(1000, len(splat.xyz) - 1), replace=False)
                distances = np.linalg.norm(splat.xyz[sample_indices + 1] - splat.xyz[sample_indices], axis=1)
            else:
                distances = np.linalg.norm(splat.xyz[1:] - splat.xyz[:-1], axis=1)
            
            avg_spacing = np.percentile(distances, 50) if len(distances) > 0 else 0.01
            # Use object size to determine scale - make it proportional to object size
            size_factor = np.mean(obj.size) * 0.02  # 2% of average object dimension
            scale_value = max(avg_spacing * 2.0, size_factor)  # At least 2x spacing or size-based
        else:
            scale_value = 0.05  # Default scale
        
        splat.scale = np.ones((len(splat.xyz), 3), dtype=np.float32) * scale_value

        # Initialize rotation (identity quaternion)
        splat.rotation = np.zeros((len(splat.xyz), 4), dtype=np.float32)
        splat.rotation[:, 0] = 1.0  # w component

        print(f"Converted object to splat: {len(splat)} points (density: {density}/m³, volume: {volume:.3f} m³, scale: {scale_value:.4f})")
        return splat
