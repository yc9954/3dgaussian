"""
Gaussian Splat Renderer
Render Gaussian Splats from multiple views for object detection
"""

import numpy as np
try:
    import open3d as o3d
    OPEN3D_AVAILABLE = True
except ImportError:
    OPEN3D_AVAILABLE = False
    o3d = None
from pathlib import Path
import cv2


class GaussianRenderer:
    """Render Gaussian Splats from multiple viewpoints"""

    def __init__(self, splat, img_width=800, img_height=600):
        """
        Initialize renderer

        Args:
            splat: GaussianSplat object
            img_width: Image width
            img_height: Image height
        """
        if not OPEN3D_AVAILABLE:
            raise ImportError(
                "Open3D is required for rendering. "
                "Install it with: pip install open3d\n"
                "Note: Open3D may not be available for Python 3.13. "
                "Consider using Python 3.11 or 3.12."
            )
        self.splat = splat
        self.img_width = img_width
        self.img_height = img_height
        self.pcd = splat.to_point_cloud()

    def generate_camera_positions(self, n_views=8, radius=None):
        """
        Generate camera positions around the scene

        Args:
            n_views: Number of views
            radius: Camera distance (auto-computed if None)

        Returns:
            List of camera positions and look-at targets
        """
        # Compute scene center and radius
        points = np.asarray(self.pcd.points)
        center = np.mean(points, axis=0)

        if radius is None:
            # Auto-compute radius from bounding box
            bbox = self.pcd.get_axis_aligned_bounding_box()
            extent = bbox.get_extent()
            radius = np.linalg.norm(extent) * 1.5

        # Generate positions on a circle around the scene
        cameras = []
        for i in range(n_views):
            angle = 2 * np.pi * i / n_views

            # Position on circle at various heights
            x = center[0] + radius * np.cos(angle)
            y = center[1] + radius * np.sin(angle)
            z = center[2] + radius * 0.3  # Slight elevation

            position = np.array([x, y, z])
            cameras.append({
                'position': position,
                'target': center,
                'up': np.array([0, 0, 1])
            })

        return cameras

    def render_view(self, camera_pos, target, up=np.array([0, 0, 1])):
        """
        Render a single view using Open3D

        Args:
            camera_pos: Camera position [x, y, z]
            target: Look-at target [x, y, z]
            up: Up vector [x, y, z]

        Returns:
            RGB image as numpy array
        """
        # Create visualizer
        vis = o3d.visualization.Visualizer()
        vis.create_window(width=self.img_width, height=self.img_height, visible=False)

        # Add point cloud
        vis.add_geometry(self.pcd)

        # Set camera parameters
        ctr = vis.get_view_control()
        ctr.set_lookat(target)
        ctr.set_front(target - camera_pos)
        ctr.set_up(up)
        ctr.set_zoom(0.8)

        # Render
        vis.poll_events()
        vis.update_renderer()

        # Capture image
        image = vis.capture_screen_float_buffer(do_render=True)
        vis.destroy_window()

        # Convert to numpy array
        image = np.asarray(image)
        image = (image * 255).astype(np.uint8)

        return image

    def render_multi_view(self, n_views=8, output_dir=None):
        """
        Render multiple views of the scene

        Args:
            n_views: Number of views
            output_dir: Directory to save images (optional)

        Returns:
            List of rendered images
        """
        cameras = self.generate_camera_positions(n_views)
        images = []

        if output_dir:
            output_dir = Path(output_dir)
            output_dir.mkdir(parents=True, exist_ok=True)

        for i, cam in enumerate(cameras):
            print(f"Rendering view {i+1}/{n_views}...")
            img = self.render_view(cam['position'], cam['target'], cam['up'])
            images.append({
                'image': img,
                'camera': cam,
                'index': i
            })

            if output_dir:
                output_path = output_dir / f"view_{i:03d}.png"
                cv2.imwrite(str(output_path), cv2.cvtColor(img, cv2.COLOR_RGB2BGR))

        print(f"Rendered {len(images)} views")
        return images

    def render_depth_view(self, camera_pos, target, up=np.array([0, 0, 1])):
        """
        Render depth map from a viewpoint

        Args:
            camera_pos: Camera position
            target: Look-at target
            up: Up vector

        Returns:
            Depth map as numpy array
        """
        # Create visualizer
        vis = o3d.visualization.Visualizer()
        vis.create_window(width=self.img_width, height=self.img_height, visible=False)

        # Add point cloud
        vis.add_geometry(self.pcd)

        # Set camera
        ctr = vis.get_view_control()
        ctr.set_lookat(target)
        ctr.set_front(target - camera_pos)
        ctr.set_up(up)
        ctr.set_zoom(0.8)

        # Render
        vis.poll_events()
        vis.update_renderer()

        # Capture depth
        depth = vis.capture_depth_float_buffer(do_render=True)
        vis.destroy_window()

        depth = np.asarray(depth)

        return depth
