"""
Gaussian Splat Loader
Load .ply, .splat, and .luma files containing 3D Gaussian Splat data
"""

import numpy as np
try:
    import open3d as o3d
    OPEN3D_AVAILABLE = True
except ImportError:
    OPEN3D_AVAILABLE = False
    o3d = None
from plyfile import PlyData, PlyElement
from pathlib import Path
import struct

try:
    import torch
    TORCH_AVAILABLE = True
except ImportError:
    TORCH_AVAILABLE = False
    torch = None


class GaussianSplat:
    """Container for Gaussian Splat data"""

    def __init__(self):
        self.xyz = None          # [N, 3] positions
        self.rgb = None          # [N, 3] colors
        self.opacity = None      # [N, 1] opacity
        self.scale = None        # [N, 3] scale
        self.rotation = None     # [N, 4] quaternion rotation
        self.sh_coeffs = None    # [N, M] spherical harmonics coefficients

    def to_point_cloud(self):
        """Convert to Open3D PointCloud"""
        if not OPEN3D_AVAILABLE:
            raise ImportError(
                "Open3D is required for point cloud conversion. "
                "Install it with: pip install open3d\n"
                "Note: Open3D may not be available for Python 3.13. "
                "Consider using Python 3.11 or 3.12."
            )
        pcd = o3d.geometry.PointCloud()
        pcd.points = o3d.utility.Vector3dVector(self.xyz)
        if self.rgb is not None:
            pcd.colors = o3d.utility.Vector3dVector(self.rgb)
        return pcd

    def get_bounds(self):
        """Get bounding box of the splat"""
        min_bound = np.min(self.xyz, axis=0)
        max_bound = np.max(self.xyz, axis=0)
        return min_bound, max_bound

    def __len__(self):
        return len(self.xyz) if self.xyz is not None else 0


class SplatLoader:
    """Load Gaussian Splat files"""

    @staticmethod
    def load(file_path):
        """
        Load Gaussian Splat from file

        Args:
            file_path: Path to .ply, .splat, or .luma file

        Returns:
            GaussianSplat object
        """
        file_path = Path(file_path)

        if not file_path.exists():
            raise FileNotFoundError(f"File not found: {file_path}")

        ext = file_path.suffix.lower()

        if ext == '.ply':
            return SplatLoader._load_ply(file_path)
        elif ext == '.splat':
            return SplatLoader._load_splat(file_path)
        elif ext == '.luma':
            return SplatLoader._load_luma(file_path)
        else:
            raise ValueError(f"Unsupported file format: {ext}")

    @staticmethod
    def _load_ply(file_path):
        """Load from PLY file"""
        plydata = PlyData.read(file_path)
        vertices = plydata['vertex']

        splat = GaussianSplat()

        # Load positions
        splat.xyz = np.stack([
            np.array(vertices['x']),
            np.array(vertices['y']),
            np.array(vertices['z'])
        ], axis=1).astype(np.float32)

        # Load colors (check multiple formats)
        if 'red' in vertices.data.dtype.names:
            splat.rgb = np.stack([
                np.array(vertices['red']),
                np.array(vertices['green']),
                np.array(vertices['blue'])
            ], axis=1).astype(np.float32) / 255.0
        elif 'f_dc_0' in vertices.data.dtype.names:
            # Spherical harmonics DC component
            dc_0 = np.array(vertices['f_dc_0'])
            dc_1 = np.array(vertices['f_dc_1'])
            dc_2 = np.array(vertices['f_dc_2'])

            # Convert SH DC to RGB
            splat.rgb = SplatLoader._sh_to_rgb(dc_0, dc_1, dc_2)

            # Load full SH coefficients if available
            sh_names = [name for name in vertices.data.dtype.names if name.startswith('f_rest_')]
            if sh_names:
                sh_data = np.stack([np.array(vertices[name]) for name in sorted(sh_names)], axis=1)
                splat.sh_coeffs = np.concatenate([
                    np.stack([dc_0, dc_1, dc_2], axis=1),
                    sh_data
                ], axis=1)

        # Load opacity
        if 'opacity' in vertices.data.dtype.names:
            splat.opacity = np.array(vertices['opacity']).astype(np.float32)
        elif 'alpha' in vertices.data.dtype.names:
            splat.opacity = np.array(vertices['alpha']).astype(np.float32)

        # Load scale
        if 'scale_0' in vertices.data.dtype.names:
            splat.scale = np.stack([
                np.array(vertices['scale_0']),
                np.array(vertices['scale_1']),
                np.array(vertices['scale_2'])
            ], axis=1).astype(np.float32)

        # Load rotation (quaternion)
        if 'rot_0' in vertices.data.dtype.names:
            splat.rotation = np.stack([
                np.array(vertices['rot_0']),
                np.array(vertices['rot_1']),
                np.array(vertices['rot_2']),
                np.array(vertices['rot_3'])
            ], axis=1).astype(np.float32)

        print(f"Loaded {len(splat)} Gaussian splats from {file_path}")
        return splat

    @staticmethod
    def _sh_to_rgb(dc_0, dc_1, dc_2):
        """Convert spherical harmonics DC component to RGB"""
        C0 = 0.28209479177387814
        rgb = 0.5 + C0 * np.stack([dc_0, dc_1, dc_2], axis=1)
        return np.clip(rgb, 0, 1).astype(np.float32)

    @staticmethod
    def _load_splat(file_path):
        """Load from .splat binary format"""
        # .splat format: binary format with packed Gaussian data
        with open(file_path, 'rb') as f:
            data = f.read()

        # Parse binary format (position, scale, rotation, opacity, SH)
        # Format: per splat: xyz(12) + scale(12) + rgba(4) + rot(16)
        bytes_per_splat = 12 + 12 + 4 + 16  # 44 bytes
        n_splats = len(data) // bytes_per_splat

        splat = GaussianSplat()
        splat.xyz = np.zeros((n_splats, 3), dtype=np.float32)
        splat.scale = np.zeros((n_splats, 3), dtype=np.float32)
        splat.rgb = np.zeros((n_splats, 3), dtype=np.float32)
        splat.opacity = np.zeros(n_splats, dtype=np.float32)
        splat.rotation = np.zeros((n_splats, 4), dtype=np.float32)

        for i in range(n_splats):
            offset = i * bytes_per_splat

            # Position (3 floats)
            splat.xyz[i] = struct.unpack('fff', data[offset:offset+12])
            offset += 12

            # Scale (3 floats)
            splat.scale[i] = struct.unpack('fff', data[offset:offset+12])
            offset += 12

            # Color + Opacity (4 bytes)
            rgba = struct.unpack('BBBB', data[offset:offset+4])
            splat.rgb[i] = np.array(rgba[:3]) / 255.0
            splat.opacity[i] = rgba[3] / 255.0
            offset += 4

            # Rotation quaternion (4 floats)
            splat.rotation[i] = struct.unpack('ffff', data[offset:offset+16])

        print(f"Loaded {len(splat)} Gaussian splats from {file_path}")
        return splat

    @staticmethod
    def _load_luma(file_path):
        """Load from .luma format (Luma AI export)"""
        # Luma format is typically a PLY with specific naming conventions
        # Try loading as PLY first
        try:
            return SplatLoader._load_ply(file_path)
        except Exception as e:
            raise ValueError(f"Failed to load .luma file: {e}")


def save_splat_ply(splat, output_path, ascii=False):
    """
    Save GaussianSplat to PLY file

    Args:
        splat: GaussianSplat object
        output_path: Output file path
        ascii: If True, save as ASCII format (default: False, binary format)
    """
    n = len(splat)

    # Prepare vertex data
    vertex_data = []
    dtype_list = [
        ('x', 'f4'), ('y', 'f4'), ('z', 'f4'),
    ]

    # Add color
    if splat.rgb is not None:
        dtype_list.extend([
            ('red', 'u1'), ('green', 'u1'), ('blue', 'u1')
        ])

    # Add opacity
    if splat.opacity is not None:
        dtype_list.append(('opacity', 'f4'))

    # Add scale
    if splat.scale is not None:
        dtype_list.extend([
            ('scale_0', 'f4'), ('scale_1', 'f4'), ('scale_2', 'f4')
        ])

    # Add rotation
    if splat.rotation is not None:
        dtype_list.extend([
            ('rot_0', 'f4'), ('rot_1', 'f4'), ('rot_2', 'f4'), ('rot_3', 'f4')
        ])

    # Add SH coefficients
    if splat.sh_coeffs is not None:
        n_sh = splat.sh_coeffs.shape[1]
        for i in range(n_sh):
            if i < 3:
                dtype_list.append((f'f_dc_{i}', 'f4'))
            else:
                dtype_list.append((f'f_rest_{i-3}', 'f4'))

    # Create structured array
    vertex_array = np.zeros(n, dtype=dtype_list)

    # Fill data
    vertex_array['x'] = splat.xyz[:, 0]
    vertex_array['y'] = splat.xyz[:, 1]
    vertex_array['z'] = splat.xyz[:, 2]

    if splat.rgb is not None:
        vertex_array['red'] = np.clip((splat.rgb[:, 0] * 255), 0, 255).astype(np.uint8)
        vertex_array['green'] = np.clip((splat.rgb[:, 1] * 255), 0, 255).astype(np.uint8)
        vertex_array['blue'] = np.clip((splat.rgb[:, 2] * 255), 0, 255).astype(np.uint8)

    if splat.opacity is not None:
        vertex_array['opacity'] = np.clip(splat.opacity, 0, 1)

    if splat.scale is not None:
        vertex_array['scale_0'] = splat.scale[:, 0]
        vertex_array['scale_1'] = splat.scale[:, 1]
        vertex_array['scale_2'] = splat.scale[:, 2]

    if splat.rotation is not None:
        vertex_array['rot_0'] = splat.rotation[:, 0]
        vertex_array['rot_1'] = splat.rotation[:, 1]
        vertex_array['rot_2'] = splat.rotation[:, 2]
        vertex_array['rot_3'] = splat.rotation[:, 3]

    if splat.sh_coeffs is not None:
        for i in range(splat.sh_coeffs.shape[1]):
            if i < 3:
                vertex_array[f'f_dc_{i}'] = splat.sh_coeffs[:, i]
            else:
                vertex_array[f'f_rest_{i-3}'] = splat.sh_coeffs[:, i]

    # Create PLY element
    vertex_element = PlyElement.describe(vertex_array, 'vertex')

    # Write PLY file
    ply_data = PlyData([vertex_element], text=ascii)
    ply_data.write(output_path)
    
    # Verify file was created
    output_path = Path(output_path)
    if output_path.exists():
        file_size = output_path.stat().st_size / (1024 * 1024)  # MB
        format_str = "ASCII" if ascii else "Binary"
        print(f"Saved {n} Gaussian splats to {output_path} ({format_str}, {file_size:.2f} MB)")
    else:
        raise IOError(f"Failed to create file: {output_path}")
