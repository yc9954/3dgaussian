"""
Scene Merger Module
Merge background splat with placed object splats
"""

import numpy as np
from ..loaders.splat_loader import GaussianSplat, save_splat_ply


class SceneMerger:
    """Merge multiple Gaussian Splats into one scene"""

    def __init__(self):
        """Initialize scene merger"""
        self.splats = []

    def add_splat(self, splat, label=None):
        """
        Add a splat to the scene

        Args:
            splat: GaussianSplat object
            label: Optional label for this splat
        """
        self.splats.append({
            'splat': splat,
            'label': label or f"splat_{len(self.splats)}"
        })
        print(f"Added splat '{label}' with {len(splat)} points")

    def merge(self):
        """
        Merge all splats into a single GaussianSplat

        Returns:
            Merged GaussianSplat object
        """
        if len(self.splats) == 0:
            raise ValueError("No splats to merge")

        print(f"Merging {len(self.splats)} splats...")

        merged = GaussianSplat()

        # Concatenate positions
        xyz_list = []
        rgb_list = []
        opacity_list = []
        scale_list = []
        rotation_list = []
        sh_coeffs_list = []

        has_opacity = all(s['splat'].opacity is not None for s in self.splats)
        has_scale = all(s['splat'].scale is not None for s in self.splats)
        has_rotation = all(s['splat'].rotation is not None for s in self.splats)
        has_sh = all(s['splat'].sh_coeffs is not None for s in self.splats)

        for item in self.splats:
            splat = item['splat']

            xyz_list.append(splat.xyz)

            if splat.rgb is not None:
                rgb_list.append(splat.rgb)
            else:
                rgb_list.append(np.ones((len(splat), 3)) * 0.5)

            if has_opacity and splat.opacity is not None:
                opacity_list.append(splat.opacity)
            elif has_opacity:
                opacity_list.append(np.ones(len(splat)))

            if has_scale and splat.scale is not None:
                scale_list.append(splat.scale)
            elif has_scale:
                scale_list.append(np.ones((len(splat), 3)) * 0.01)

            if has_rotation and splat.rotation is not None:
                rotation_list.append(splat.rotation)
            elif has_rotation:
                rot = np.zeros((len(splat), 4))
                rot[:, 0] = 1.0  # Identity quaternion
                rotation_list.append(rot)

            if has_sh and splat.sh_coeffs is not None:
                sh_coeffs_list.append(splat.sh_coeffs)

        # Merge arrays
        merged.xyz = np.concatenate(xyz_list, axis=0)
        merged.rgb = np.concatenate(rgb_list, axis=0)

        if has_opacity:
            merged.opacity = np.concatenate(opacity_list, axis=0)

        if has_scale:
            merged.scale = np.concatenate(scale_list, axis=0)

        if has_rotation:
            merged.rotation = np.concatenate(rotation_list, axis=0)

        if has_sh and len(sh_coeffs_list) > 0:
            # Check if all have same number of SH coefficients
            sh_dims = [sh.shape[1] for sh in sh_coeffs_list]
            if len(set(sh_dims)) == 1:
                merged.sh_coeffs = np.concatenate(sh_coeffs_list, axis=0)

        print(f"Merged scene: {len(merged)} total points")
        return merged

    def export(self, output_path, ascii=False):
        """
        Merge and export scene to file

        Args:
            output_path: Output file path (.ply)
            ascii: If True, save as ASCII format
        """
        merged = self.merge()
        save_splat_ply(merged, output_path, ascii=ascii)
        return merged


class SceneComposer:
    """High-level scene composition"""

    def __init__(self, background_splat):
        """
        Initialize scene composer

        Args:
            background_splat: Background GaussianSplat
        """
        self.background = background_splat
        self.objects = []

    def add_object(self, object_splat, metadata=None):
        """
        Add an object to the scene

        Args:
            object_splat: GaussianSplat for the object
            metadata: Optional metadata (position, label, etc.)
        """
        self.objects.append({
            'splat': object_splat,
            'metadata': metadata or {}
        })
        print(f"Added object: {len(object_splat)} points")

    def compose(self):
        """
        Compose final scene

        Returns:
            Merged GaussianSplat
        """
        merger = SceneMerger()

        # Add background
        merger.add_splat(self.background, label='background')

        # Add objects (preserve original colors and appearance)
        for i, obj in enumerate(self.objects):
            label = obj['metadata'].get('label', f'object_{i}')
            obj_splat = obj['splat']
            
            # Preserve original colors - only apply default if no colors exist
            if obj_splat.rgb is not None:
                # Check if colors are uniform/default (likely no original colors)
                rgb_mean = np.mean(obj_splat.rgb, axis=0)
                rgb_std = np.std(obj_splat.rgb, axis=0)
                
                # If colors are too uniform (std < 0.01), they might be default colors
                # In that case, keep them as is (they're already from the mesh)
                # Only override if explicitly requested via metadata
                if 'force_color' in obj['metadata']:
                    # Force a specific color if requested
                    force_color = obj['metadata']['force_color']
                    obj_splat.rgb = np.ones_like(obj_splat.rgb) * np.array(force_color)
                # Otherwise, preserve original colors
            
            # Slightly increase opacity for better visibility (but not too much)
            if obj_splat.opacity is not None:
                obj_splat.opacity = np.clip(obj_splat.opacity * 1.1, 0, 1)
            
            merger.add_splat(obj_splat, label=label)

        return merger.merge()

    def export(self, output_path, ascii=False):
        """
        Compose and export scene

        Args:
            output_path: Output file path
            ascii: If True, save as ASCII format
        """
        composed = self.compose()
        save_splat_ply(composed, output_path, ascii=ascii)
        print(f"Exported composed scene to {output_path}")
        return composed


def merge_splat_files(input_files, output_file):
    """
    Merge multiple splat files into one

    Args:
        input_files: List of input .ply file paths
        output_file: Output .ply file path
    """
    from ..loaders.splat_loader import SplatLoader

    merger = SceneMerger()

    for i, file_path in enumerate(input_files):
        print(f"Loading {file_path}...")
        splat = SplatLoader.load(file_path)
        merger.add_splat(splat, label=f"input_{i}")

    merger.export(output_file)
    print(f"Merged {len(input_files)} files into {output_file}")
