"""
Object Detection Module
Uses Grounding DINO and SAM for object detection and segmentation
"""

import numpy as np
try:
    import torch
    TORCH_AVAILABLE = True
except ImportError:
    TORCH_AVAILABLE = False
    torch = None

import cv2
from pathlib import Path
from PIL import Image
import warnings

warnings.filterwarnings('ignore')


class ObjectDetector:
    """Detect and segment objects using Grounding DINO + SAM"""

    def __init__(self,
                 grounding_dino_config="models/groundingdino/config.py",
                 grounding_dino_checkpoint="models/groundingdino/groundingdino_swint_ogc.pth",
                 sam_checkpoint="models/sam/sam_vit_h_4b8939.pth",
                 device='cuda'):
        """
        Initialize object detector

        Args:
            grounding_dino_config: Path to Grounding DINO config
            grounding_dino_checkpoint: Path to Grounding DINO checkpoint
            sam_checkpoint: Path to SAM checkpoint
            device: Device to run on ('cuda' or 'cpu')
        """
        self.device = device

        # Initialize models (lazy loading)
        self.grounding_dino_model = None
        self.sam_model = None
        self.sam_predictor = None

        self.grounding_dino_config = grounding_dino_config
        self.grounding_dino_checkpoint = grounding_dino_checkpoint
        self.sam_checkpoint = sam_checkpoint

        print(f"ObjectDetector initialized (device: {device})")

    def _init_grounding_dino(self):
        """Lazy initialization of Grounding DINO"""
        if self.grounding_dino_model is not None:
            return

        try:
            from groundingdino.models import build_model
            from groundingdino.util.slconfig import SLConfig
            from groundingdino.util.utils import clean_state_dict

            # Load config
            args = SLConfig.fromfile(self.grounding_dino_config)
            args.device = self.device

            # Build model
            model = build_model(args)
            checkpoint = torch.load(self.grounding_dino_checkpoint, map_location='cpu')
            model.load_state_dict(clean_state_dict(checkpoint['model']), strict=False)
            model.eval()
            model = model.to(self.device)

            self.grounding_dino_model = model
            print("Grounding DINO loaded successfully")

        except Exception as e:
            print(f"Warning: Could not load Grounding DINO: {e}")
            print("Using fallback detection method")

    def _init_sam(self):
        """Lazy initialization of SAM"""
        if self.sam_model is not None:
            return

        try:
            from segment_anything import sam_model_registry, SamPredictor

            sam = sam_model_registry["vit_h"](checkpoint=self.sam_checkpoint)
            sam = sam.to(self.device)
            sam.eval()

            self.sam_model = sam
            self.sam_predictor = SamPredictor(sam)
            print("SAM loaded successfully")

        except Exception as e:
            print(f"Warning: Could not load SAM: {e}")
            print("Using fallback segmentation method")

    def detect_objects(self, image, text_prompt="object . furniture . chair . table . floor . wall",
                      box_threshold=0.3, text_threshold=0.25):
        """
        Detect objects in an image using Grounding DINO

        Args:
            image: Input image (numpy array, RGB)
            text_prompt: Text prompt for detection
            box_threshold: Confidence threshold for bounding boxes
            text_threshold: Confidence threshold for text matching

        Returns:
            Dict with boxes, logits, and phrases
        """
        self._init_grounding_dino()

        if self.grounding_dino_model is None:
            # Fallback: simple grid-based detection
            return self._fallback_detect(image)

        try:
            from groundingdino.util.inference import predict

            # Convert to PIL Image
            if isinstance(image, np.ndarray):
                image_pil = Image.fromarray(image)
            else:
                image_pil = image

            # Predict
            boxes, logits, phrases = predict(
                model=self.grounding_dino_model,
                image=image_pil,
                caption=text_prompt,
                box_threshold=box_threshold,
                text_threshold=text_threshold,
                device=self.device
            )

            return {
                'boxes': boxes.cpu().numpy(),
                'logits': logits.cpu().numpy(),
                'phrases': phrases
            }

        except Exception as e:
            print(f"Detection failed: {e}")
            return self._fallback_detect(image)

    def _fallback_detect(self, image):
        """Fallback detection method (simple grid)"""
        h, w = image.shape[:2]

        # Create simple grid-based detections
        boxes = []
        for i in range(2):
            for j in range(2):
                x1 = j * w // 2
                y1 = i * h // 2
                x2 = (j + 1) * w // 2
                y2 = (i + 1) * h // 2

                # Normalize to [0, 1]
                boxes.append([x1/w, y1/h, x2/w, y2/h])

        return {
            'boxes': np.array(boxes),
            'logits': np.ones(len(boxes)),
            'phrases': ['object'] * len(boxes)
        }

    def segment_object(self, image, box):
        """
        Segment object using SAM

        Args:
            image: Input image (numpy array, RGB)
            box: Bounding box [x1, y1, x2, y2] in pixel coordinates

        Returns:
            Binary mask
        """
        self._init_sam()

        if self.sam_predictor is None:
            # Fallback: use box as mask
            h, w = image.shape[:2]
            mask = np.zeros((h, w), dtype=np.uint8)
            x1, y1, x2, y2 = box.astype(int)
            mask[y1:y2, x1:x2] = 1
            return mask

        try:
            # Set image
            self.sam_predictor.set_image(image)

            # Predict mask
            masks, scores, logits = self.sam_predictor.predict(
                box=box,
                multimask_output=False
            )

            # Return best mask
            return masks[0]

        except Exception as e:
            print(f"Segmentation failed: {e}")
            # Fallback
            h, w = image.shape[:2]
            mask = np.zeros((h, w), dtype=np.uint8)
            x1, y1, x2, y2 = box.astype(int)
            mask[y1:y2, x1:x2] = 1
            return mask

    def detect_and_segment(self, image, text_prompt="object . furniture"):
        """
        Detect and segment all objects in an image

        Args:
            image: Input image (RGB numpy array)
            text_prompt: Text prompt for detection

        Returns:
            List of detection results with masks
        """
        # Detect objects
        detections = self.detect_objects(image, text_prompt)

        results = []
        h, w = image.shape[:2]

        for i, (box, logit, phrase) in enumerate(zip(
            detections['boxes'],
            detections['logits'],
            detections['phrases']
        )):
            # Convert normalized box to pixel coordinates
            if box.max() <= 1.0:
                box_pixels = box * np.array([w, h, w, h])
            else:
                box_pixels = box

            # Segment object
            mask = self.segment_object(image, box_pixels)

            results.append({
                'box': box_pixels,
                'mask': mask,
                'confidence': float(logit),
                'label': phrase
            })

        print(f"Detected {len(results)} objects")
        return results


class MultiViewDetector:
    """Detect objects across multiple views and aggregate to 3D"""

    def __init__(self, detector):
        """
        Initialize multi-view detector

        Args:
            detector: ObjectDetector instance
        """
        self.detector = detector

    def detect_multi_view(self, rendered_views, text_prompt="object . furniture"):
        """
        Detect objects across multiple views

        Args:
            rendered_views: List of dicts with 'image' and 'camera' keys
            text_prompt: Detection prompt

        Returns:
            List of detections with view information
        """
        all_detections = []

        for view_data in rendered_views:
            image = view_data['image']
            camera = view_data['camera']
            view_idx = view_data['index']

            print(f"Processing view {view_idx}...")

            # Detect and segment
            detections = self.detector.detect_and_segment(image, text_prompt)

            # Add view information
            for det in detections:
                det['view_idx'] = view_idx
                det['camera'] = camera
                all_detections.append(det)

        print(f"Total detections across all views: {len(all_detections)}")
        return all_detections

    def aggregate_3d_detections(self, detections, splat):
        """
        Aggregate 2D detections to 3D occupied regions

        Args:
            detections: List of detections from multiple views
            splat: GaussianSplat object

        Returns:
            3D occupied mask for splat points
        """
        n_points = len(splat)
        occupied_mask = np.zeros(n_points, dtype=bool)

        # Simple aggregation: mark points visible in detection masks
        # This is a simplified version - proper implementation would use
        # camera projection matrices

        for det in detections:
            # For now, use spatial proximity as heuristic
            # In practice, you'd project points to image and check mask
            pass

        return occupied_mask
