"""
Step 4: Red Mark Detection with UI Element Rejection
Uses 3-layer rejection pipeline to filter UI elements while keeping error marks:
1. Rectangle geometry rejection (perfect rectangles = UI)
2. Interior uniformity test (flat backgrounds = UI)
3. Stroke analysis (consistent strokes = UI borders)
"""

import os
import sys
import cv2
import numpy as np
import json
from pathlib import Path
from typing import Dict, List, Optional, Tuple
from dataclasses import dataclass, asdict
from loguru import logger
import yaml
import argparse

sys.path.append(str(Path(__file__).parent.parent))
from src.utils.file_utils import (
    validate_file_exists,
    create_directory,
    get_file_info
)
from src.utils.image_utils import (
    load_image,
    save_image
)


@dataclass
class RedMarkDetection:
    """Single red mark detection"""
    mark_id: str
    bbox: List[int]
    center: List[int]
    area: int
    confidence: str


@dataclass
class SlideDetectionResult:
    """Detection result for a single slide"""
    slide_name: str
    source_mask: str
    red_marks: List[RedMarkDetection]
    total_marks: int
    rejected_rectangles: int
    rejected_uniform: int
    rejected_ui_stroke: int
    status: str
    error_message: Optional[str] = None


@dataclass
class BatchDetectionResult:
    """Detection result for multiple slides"""
    total_slides: int
    processed_slides: int
    failed_slides: int
    total_marks_detected: int
    total_ui_rejected: int
    results: List[SlideDetectionResult]
    output_file: str


class UIRejectingRedDetector:
    """Detects red error marks by rejecting UI elements"""
    
    def __init__(self, config_path: str = "config/config.yaml"):
        self.config = self._load_config(config_path)
        self.setup_logging()
    
    def _load_config(self, config_path: str) -> dict:
        try:
            with open(config_path, 'r') as f:
                config = yaml.safe_load(f)
                return config.get('contour_detection', {})
        except Exception as e:
            logger.warning(f"Could not load config: {e}")
            return {
                'min_area': 100,
                'max_area_percent': 50,
                'merge_distance': 20,
                
                # Rectangle rejection
                'rectangle_approx_epsilon': 0.02,
                'rectangle_angle_tolerance': 15,
                
                # Uniformity rejection
                'uniform_std_threshold': 15,
                'uniform_sample_margin': 0.15,
                
                # Stroke rejection
                'ui_stroke_min': 3,
                'ui_stroke_max': 6,
                'ui_stroke_variance': 0.3
            }
    
    def setup_logging(self):
        logger.add(
            "output/logs/step4_ui_rejecting_detection_{time}.log",
            rotation="10 MB",
            retention="7 days",
            level="DEBUG"
        )
    
    # ==================== LAYER 1: RECTANGLE GEOMETRY REJECTION ====================
    
    def is_rectangle(self, contour: np.ndarray) -> bool:
        """
        Check if contour is a near-perfect rectangle (UI element)
        
        Returns True if contour is rectangle-like (should REJECT)
        """
        # Approximate contour to polygon
        epsilon = self.config.get('rectangle_approx_epsilon', 0.02) * cv2.arcLength(contour, True)
        approx = cv2.approxPolyDP(contour, epsilon, True)
        
        # Must have exactly 4 corners
        if len(approx) != 4:
            return False
        
        # Check if convex (rectangles are convex)
        if not cv2.isContourConvex(approx):
            return False
        
        # Check angles (should be ~90 degrees)
        angle_tolerance = self.config.get('rectangle_angle_tolerance', 15)
        
        for i in range(4):
            pt1 = approx[i][0]
            pt2 = approx[(i + 1) % 4][0]
            pt3 = approx[(i + 2) % 4][0]
            
            # Calculate angle
            vec1 = pt1 - pt2
            vec2 = pt3 - pt2
            
            cos_angle = np.dot(vec1, vec2) / (np.linalg.norm(vec1) * np.linalg.norm(vec2) + 1e-10)
            angle = np.abs(np.degrees(np.arccos(np.clip(cos_angle, -1.0, 1.0))))
            
            # Should be close to 90 degrees
            if not (90 - angle_tolerance <= angle <= 90 + angle_tolerance):
                return False
        
        logger.debug("Rejected: Perfect rectangle (UI element)")
        return True
    
    # ==================== LAYER 2: INTERIOR UNIFORMITY TEST ====================
    
    def is_uniform_fill(self, bbox: Tuple[int, int, int, int], image: np.ndarray) -> bool:
        """
        Check if interior has uniform/flat background (UI element)
        
        Returns True if uniform (should REJECT)
        """
        x, y, w, h = bbox
        
        # Calculate sample region (inner area, avoid edges)
        margin_ratio = self.config.get('uniform_sample_margin', 0.15)
        margin_w = int(w * margin_ratio)
        margin_h = int(h * margin_ratio)
        
        # Ensure minimum margins
        margin_w = max(3, margin_w)
        margin_h = max(3, margin_h)
        
        # Check if region large enough
        if h <= 2 * margin_h or w <= 2 * margin_w:
            return False
        
        # Extract interior region
        roi = image[y + margin_h:y + h - margin_h, x + margin_w:x + w - margin_w]
        
        if roi.size == 0:
            return False
        
        # Convert to grayscale
        if len(roi.shape) == 3:
            roi_gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
        else:
            roi_gray = roi
        
        # Calculate standard deviation
        std = np.std(roi_gray)
        
        threshold = self.config.get('uniform_std_threshold', 15)
        
        if std < threshold:
            logger.debug(f"Rejected: Uniform fill (std={std:.1f} < {threshold})")
            return True
        
        return False
    
    # ==================== LAYER 3: STROKE VS REGION TEST ====================
    
    def is_ui_stroke(self, contour: np.ndarray) -> bool:
        """
        Check if contour has consistent stroke (UI border)
        
        Returns True if consistent stroke (should REJECT)
        """
        perimeter = cv2.arcLength(contour, True)
        area = cv2.contourArea(contour)
        
        if perimeter == 0:
            return False
        
        # Calculate stroke ratio
        stroke_ratio = area / perimeter
        
        # UI borders have consistent stroke (3-6 pixels typically)
        # Scribbles have varying stroke (0.5-20 pixels)
        ui_min = self.config.get('ui_stroke_min', 3)
        ui_max = self.config.get('ui_stroke_max', 6)
        
        if ui_min <= stroke_ratio <= ui_max:
            # Check if stroke is TOO consistent (low variance)
            # Sample multiple points and check thickness variance
            # For now, use simple range check
            logger.debug(f"Rejected: Consistent UI stroke (ratio={stroke_ratio:.1f})")
            return True
        
        return False
    
    # ==================== COMBINED DECISION LOGIC ====================
    
    def is_valid_error_mark(
        self,
        contour: np.ndarray,
        bbox: Tuple[int, int, int, int],
        image: np.ndarray
    ) -> Tuple[bool, str]:
        """
        Combined rejection pipeline
        
        Returns (should_keep, rejection_reason)
        """
        # Layer 1: Rectangle geometry
        if self.is_rectangle(contour):
            return False, "rectangle"
        
        # Layer 2: Interior uniformity
        if self.is_uniform_fill(bbox, image):
            return False, "uniform"
        
        # Layer 3: UI stroke
        if self.is_ui_stroke(contour):
            return False, "ui_stroke"
        
        # Passed all tests - keep it
        return True, "valid"
    
    # ==================== BASIC FILTERS ====================
    
    def filter_by_area(self, contour: np.ndarray, image_shape: Tuple[int, int]) -> bool:
        """Basic area filter"""
        area = cv2.contourArea(contour)
        
        min_area = self.config.get('min_area', 100)
        if area < min_area:
            return False
        
        max_area_percent = self.config.get('max_area_percent', 50)
        image_area = image_shape[0] * image_shape[1]
        max_area = (max_area_percent / 100.0) * image_area
        
        if area > max_area:
            return False
        
        return True
    
    def merge_nearby_boxes(self, boxes: List[Tuple[int, int, int, int]]) -> List[Tuple[int, int, int, int]]:
        """Merge bounding boxes that are very close"""
        if len(boxes) <= 1:
            return boxes
        
        merge_distance = self.config.get('merge_distance', 20)
        merged = []
        used = set()
        
        for i, box1 in enumerate(boxes):
            if i in used:
                continue
            
            x1, y1, w1, h1 = box1
            cx1, cy1 = x1 + w1//2, y1 + h1//2
            
            group = [box1]
            used.add(i)
            
            for j, box2 in enumerate(boxes[i+1:], start=i+1):
                if j in used:
                    continue
                
                x2, y2, w2, h2 = box2
                cx2, cy2 = x2 + w2//2, y2 + h2//2
                
                distance = np.sqrt((cx1 - cx2)**2 + (cy1 - cy2)**2)
                
                if distance < merge_distance:
                    group.append(box2)
                    used.add(j)
            
            if len(group) == 1:
                merged.append(box1)
            else:
                all_x = [b[0] for b in group]
                all_y = [b[1] for b in group]
                all_x2 = [b[0] + b[2] for b in group]
                all_y2 = [b[1] + b[3] for b in group]
                
                min_x = min(all_x)
                min_y = min(all_y)
                max_x = max(all_x2)
                max_y = max(all_y2)
                
                merged.append((min_x, min_y, max_x - min_x, max_y - min_y))
        
        return merged
    
    # ==================== DETECTION PIPELINE ====================
    
    def detect_red_contours(
        self,
        mask_path: str,
        image_path: str,
        slide_name: str
    ) -> Tuple[List[RedMarkDetection], Dict[str, int]]:
        """Detect red error marks using UI rejection pipeline"""
        
        logger.info(f"Detecting red marks with UI rejection: {mask_path}")
        
        # Load mask
        mask = load_image(mask_path)
        if mask is None:
            return [], {'rectangle': 0, 'uniform': 0, 'ui_stroke': 0}
        
        if len(mask.shape) == 3:
            mask = cv2.cvtColor(mask, cv2.COLOR_BGR2GRAY)
        
        # Load original image for uniformity test
        original = load_image(image_path)
        if original is None:
            logger.warning("Could not load original image, skipping uniformity test")
            original = cv2.cvtColor(mask, cv2.COLOR_GRAY2BGR)
        
        # Find contours
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        
        logger.info(f"Found {len(contours)} raw contours")
        
        # Rejection statistics
        rejection_stats = {
            'rectangle': 0,
            'uniform': 0,
            'ui_stroke': 0
        }
        
        valid_boxes = []
        
        for contour in contours:
            # Basic area filter
            if not self.filter_by_area(contour, mask.shape):
                continue
            
            x, y, w, h = cv2.boundingRect(contour)
            
            # Apply 3-layer rejection
            is_valid, reason = self.is_valid_error_mark(contour, (x, y, w, h), original)
            
            if not is_valid:
                rejection_stats[reason] += 1
                continue
            
            # Passed all tests
            valid_boxes.append((x, y, w, h))
        
        total_rejected = sum(rejection_stats.values())
        logger.info(f"Valid marks: {len(valid_boxes)}, UI rejected: {total_rejected}")
        logger.info(f"  Rectangles: {rejection_stats['rectangle']}")
        logger.info(f"  Uniform fills: {rejection_stats['uniform']}")
        logger.info(f"  UI strokes: {rejection_stats['ui_stroke']}")
        
        # Merge nearby
        merged_boxes = self.merge_nearby_boxes(valid_boxes)
        
        # Create detections
        detections = []
        for idx, (x, y, w, h) in enumerate(merged_boxes, start=1):
            mark_id = f"{slide_name}_red_{idx:03d}"
            area = w * h
            
            confidence = "high" if area > 500 else "medium" if area > 200 else "low"
            
            detections.append(RedMarkDetection(
                mark_id=mark_id,
                bbox=[x, y, w, h],
                center=[x + w//2, y + h//2],
                area=area,
                confidence=confidence
            ))
        
        logger.info(f"✅ Final: {len(detections)} red error marks")
        return detections, rejection_stats
    
    def detect_slide(self, slide_name: str, mask_dir: str, image_dir: str) -> SlideDetectionResult:
        """Detect all red marks in a slide"""
        logger.info(f"Processing slide: {slide_name}")
        
        try:
            mask_path = str(Path(mask_dir) / f"{slide_name}_red_mask.png")
            image_path = str(Path(image_dir) / f"{slide_name}_enhanced.png")
            
            if not os.path.exists(image_path):
                image_path = str(Path(image_dir) / f"{slide_name}.png")
            
            if not os.path.exists(mask_path):
                return SlideDetectionResult(
                    slide_name=slide_name,
                    source_mask="",
                    red_marks=[],
                    total_marks=0,
                    rejected_rectangles=0,
                    rejected_uniform=0,
                    rejected_ui_stroke=0,
                    status="failed",
                    error_message="Mask not found"
                )
            
            red_marks, stats = self.detect_red_contours(mask_path, image_path, slide_name)
            
            return SlideDetectionResult(
                slide_name=slide_name,
                source_mask=mask_path,
                red_marks=red_marks,
                total_marks=len(red_marks),
                rejected_rectangles=stats['rectangle'],
                rejected_uniform=stats['uniform'],
                rejected_ui_stroke=stats['ui_stroke'],
                status="success"
            )
            
        except Exception as e:
            logger.error(f"Detection failed: {e}")
            return SlideDetectionResult(
                slide_name=slide_name,
                source_mask="",
                red_marks=[],
                total_marks=0,
                rejected_rectangles=0,
                rejected_uniform=0,
                rejected_ui_stroke=0,
                status="failed",
                error_message=str(e)
            )
    
    def detect_batch(
        self,
        mask_dir: str,
        image_dir: str,
        output_dir: Optional[str] = None
    ) -> BatchDetectionResult:
        """Detect red marks in all slides"""
        logger.info(f"Batch detection with UI rejection: {mask_dir}")
        
        mask_files = list(Path(mask_dir).glob("*_red_mask.png"))
        slide_names = sorted(set(f.stem.replace('_red_mask', '') for f in mask_files))
        
        logger.info(f"Found {len(slide_names)} slides")
        
        if not slide_names:
            return BatchDetectionResult(
                total_slides=0, processed_slides=0, failed_slides=0,
                total_marks_detected=0, total_ui_rejected=0,
                results=[], output_file=""
            )
        
        results = []
        for slide_name in slide_names:
            result = self.detect_slide(slide_name, mask_dir, image_dir)
            results.append(result)
        
        processed = sum(1 for r in results if r.status == "success")
        total_marks = sum(r.total_marks for r in results)
        total_rejected = sum(r.rejected_rectangles + r.rejected_uniform + r.rejected_ui_stroke
                           for r in results)
        
        if output_dir is None:
            output_dir = f"output/detections/{Path(mask_dir).name}"
        create_directory(output_dir)
        
        output_file = str(Path(output_dir) / "red_detections.json")
        self.save_detections_json(results, output_file)
        
        logger.info(f"✅ Batch complete: {total_marks} marks, {total_rejected} UI elements rejected")
        
        return BatchDetectionResult(
            total_slides=len(slide_names),
            processed_slides=processed,
            failed_slides=len(slide_names) - processed,
            total_marks_detected=total_marks,
            total_ui_rejected=total_rejected,
            results=results,
            output_file=output_file
        )
    
    def save_detections_json(self, results: List[SlideDetectionResult], output_path: str):
        """Save detections to JSON"""
        try:
            data = {}
            for result in results:
                if result.status == "success":
                    data[result.slide_name] = {
                        'source_mask': result.source_mask,
                        'red_marks': [asdict(m) for m in result.red_marks],
                        'total_marks': result.total_marks,
                        'rejection_stats': {
                            'rectangles': result.rejected_rectangles,
                            'uniform': result.rejected_uniform,
                            'ui_stroke': result.rejected_ui_stroke
                        }
                    }
            
            with open(output_path, 'w') as f:
                json.dump(data, f, indent=2)
            logger.info(f"Saved: {output_path}")
        except Exception as e:
            logger.error(f"Save failed: {e}")
    
    def visualize_detections(self, image_path: str, detections: SlideDetectionResult, output_path: str):
        """Create visualization"""
        try:
            image = load_image(image_path)
            if image is None:
                return False
            
            for mark in detections.red_marks:
                x, y, w, h = mark.bbox
                cv2.rectangle(image, (x, y), (x+w, y+h), (0, 0, 255), 2)
                cv2.putText(image, mark.mark_id, (x, y-5),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 0, 255), 1)
            
            return save_image(image, output_path)
        except Exception as e:
            logger.error(f"Visualization failed: {e}")
            return False


def main():
    parser = argparse.ArgumentParser(description="Red mark detection with UI rejection")
    parser.add_argument("masks", help="Masks directory")
    parser.add_argument("images", help="Preprocessed images directory")
    parser.add_argument("-o", "--output", help="Output directory")
    parser.add_argument("-c", "--config", default="config/config.yaml")
    parser.add_argument("-v", "--verbose", action="store_true")
    parser.add_argument("--visualize", action="store_true")
    
    args = parser.parse_args()
    
    if args.verbose:
        logger.add(sys.stderr, level="DEBUG")
    else:
        logger.add(sys.stderr, level="INFO")
    
    detector = UIRejectingRedDetector(args.config)
    result = detector.detect_batch(args.masks, args.images, args.output)
    
    print(f"\n UI-rejecting detection complete")
    print(f" Slides: {result.processed_slides}/{result.total_slides}")
    print(f" Error marks: {result.total_marks_detected}")
    print(f" UI elements rejected: {result.total_ui_rejected}")
    print(f" Output: {result.output_file}")
    
    if args.visualize:
        print("\n🎨 Creating visualizations...")
        vis_dir = str(Path(result.output_file).parent / "visualizations")
        create_directory(vis_dir)
        
        for res in result.results:
            if res.status == "success":
                img_path = Path(args.images) / f"{res.slide_name}_enhanced.png"
                if not img_path.exists():
                    img_path = Path(args.images) / f"{res.slide_name}.png"
                
                if img_path.exists():
                    vis_path = str(Path(vis_dir) / f"{res.slide_name}_red_detections.png")
                    detector.visualize_detections(str(img_path), res, vis_path)


if __name__ == "__main__":
    main()

#python src\step4_red_contour_detection.py output\masks\2D-QC_T100309-U06-LR-001_SM_With-short-Codes\ --visualize output\preprocessed\2D-QC_T100309-U06-LR-001_SM_With-short-Codes\ -v --visualize