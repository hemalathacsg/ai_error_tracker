"""
Step 3: Red Mark Detection (Errors Only)
Detects only red marks (errors) using HSV color space
"""

import os
import sys
import cv2
import numpy as np
from pathlib import Path
from typing import Dict, List, Optional, Tuple
from dataclasses import dataclass
from loguru import logger
import yaml
import argparse

# Add parent directory to path for imports
sys.path.append(str(Path(__file__).parent.parent))
from src.utils.file_utils import (
    validate_file_exists,
    create_directory,
    list_files_in_directory,
    get_file_info
)
from src.utils.image_utils import (
    load_image,
    save_image
)


@dataclass
class RedDetectionResult:
    """Result from red mark detection on a single image"""
    source_file: str
    output_dir: Optional[str]
    status: str  # success, failed
    error_message: Optional[str] = None
    mask_path: Optional[str] = None
    red_pixels: Optional[int] = None


@dataclass
class BatchRedDetectionResult:
    """Result from red mark detection on multiple images"""
    total_images: int
    processed_images: int
    failed_images: int
    results: List[RedDetectionResult]
    output_directory: str


class RedMarkDetector:
    """Detects red error marks in engineering drawings using HSV color space"""
    
    def __init__(self, config_path: str = "config/config.yaml"):
        """Initialize detector with configuration"""
        self.config = self._load_config(config_path)
        self.setup_logging()
    
    def _load_config(self, config_path: str) -> dict:
        """Load configuration from YAML file"""
        try:
            with open(config_path, 'r') as f:
                config = yaml.safe_load(f)
                return config.get('color_detection', {})
        except Exception as e:
            logger.warning(f"Could not load config from {config_path}: {e}")
            # Return default config
            return {
                'red_hue_ranges': [[0, 10], [160, 179]],
                'saturation_min': 100,
                'value_min': 100
            }
    
    def setup_logging(self):
        """Configure logging"""
        logger.add(
            "output/logs/step3_red_detection_{time}.log",
            rotation="10 MB",
            retention="7 days",
            level="DEBUG"
        )
    
    def detect_red(self, hsv_image: np.ndarray) -> np.ndarray:
        """
        Detect red color marks (errors)
        
        Red wraps around HSV spectrum, so we need two ranges:
        - Range 1: [0, 10] (red-orange boundary)
        - Range 2: [160, 179] (purple-red boundary)
        """
        try:
            # Get HSV ranges from config
            hue_ranges = self.config.get('red_hue_ranges', [[0, 10], [160, 179]])
            sat_min = self.config.get('saturation_min', 100)
            val_min = self.config.get('value_min', 100)
            
            # First red range (0-10)
            lower_red1 = np.array([hue_ranges[0][0], sat_min, val_min])
            upper_red1 = np.array([hue_ranges[0][1], 255, 255])
            mask1 = cv2.inRange(hsv_image, lower_red1, upper_red1)
            
            # Second red range (160-179)
            lower_red2 = np.array([hue_ranges[1][0], sat_min, val_min])
            upper_red2 = np.array([hue_ranges[1][1], 255, 255])
            mask2 = cv2.inRange(hsv_image, lower_red2, upper_red2)
            
            # Combine both masks
            red_mask = cv2.bitwise_or(mask1, mask2)
            
            pixel_count = np.count_nonzero(red_mask)
            logger.debug(f"Red detection: {pixel_count} pixels")
            
            return red_mask
            
        except Exception as e:
            logger.error(f"Red detection failed: {e}")
            return np.zeros(hsv_image.shape[:2], dtype=np.uint8)
    
    def detect_red_marks(self, image_path: str, output_dir: Optional[str] = None) -> RedDetectionResult:
        """
        Detect red marks in a single image
        
        Pipeline:
        1. Load preprocessed image
        2. Convert BGR to HSV
        3. Detect red color only
        4. Save binary mask
        5. Return detection results
        """
        logger.info(f"Detecting red marks: {image_path}")
        
        # Validate input
        if not validate_file_exists(image_path):
            return RedDetectionResult(
                source_file=image_path,
                output_dir=None,
                status="failed",
                error_message="File not found"
            )
        
        try:
            # Load image
            image = load_image(image_path)
            if image is None:
                return RedDetectionResult(
                    source_file=image_path,
                    output_dir=None,
                    status="failed",
                    error_message="Failed to load image"
                )
            
            # Convert BGR to HSV
            hsv_image = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
            logger.debug(f"Converted to HSV: {hsv_image.shape}")
            
            # Detect red marks
            red_mask = self.detect_red(hsv_image)
            
            # Setup output directory
            if output_dir is None:
                file_info = get_file_info(image_path)
                parent_folder = Path(image_path).parent.name
                output_dir = f"output/masks/{parent_folder}"
            
            create_directory(output_dir)
            
            # Generate output filename
            file_info = get_file_info(image_path)
            base_name = file_info['stem'].replace('_enhanced', '')
            output_filename = f"{base_name}_red_mask.png"
            output_path = str(Path(output_dir) / output_filename)
            
            # Save mask
            success = save_image(red_mask, output_path)
            
            if success:
                red_pixels = int(np.count_nonzero(red_mask))
                logger.info(f"✅ Red detection complete: {red_pixels:,} pixels")
                
                return RedDetectionResult(
                    source_file=image_path,
                    output_dir=output_dir,
                    status="success",
                    mask_path=output_path,
                    red_pixels=red_pixels
                )
            else:
                return RedDetectionResult(
                    source_file=image_path,
                    output_dir=None,
                    status="failed",
                    error_message="Failed to save mask"
                )
        
        except Exception as e:
            logger.error(f"Red detection failed: {e}")
            return RedDetectionResult(
                source_file=image_path,
                output_dir=None,
                status="failed",
                error_message=str(e)
            )
    
    def detect_batch(
        self,
        input_dir: str,
        output_dir: Optional[str] = None,
        file_pattern: str = "*_enhanced.png"
    ) -> BatchRedDetectionResult:
        """
        Detect red marks in all images in a directory
        
        Args:
            input_dir: Directory containing preprocessed images from Step 2
            output_dir: Directory to save masks
            file_pattern: File pattern to match (default: *_enhanced.png)
        """
        logger.info(f"Batch red detection: {input_dir}")
        
        # List all images
        image_files = list(Path(input_dir).glob(file_pattern))
        
        if not image_files:
            logger.warning(f"No images found matching pattern: {file_pattern}")
            return BatchRedDetectionResult(
                total_images=0,
                processed_images=0,
                failed_images=0,
                results=[],
                output_directory=output_dir or ""
            )
        
        logger.info(f"Found {len(image_files)} images to process")
        
        # Setup output directory
        if output_dir is None:
            parent_name = Path(input_dir).name
            output_dir = f"output/detections/{parent_name}"
        create_directory(output_dir)
        
        # Process each image
        results = []
        for image_path in image_files:
            result = self.detect_red_marks(str(image_path), output_dir)
            results.append(result)
        
        # Calculate statistics
        processed = sum(1 for r in results if r.status == "success")
        failed = sum(1 for r in results if r.status == "failed")
        total_red_pixels = sum(r.red_pixels for r in results if r.red_pixels is not None)
        
        # Save JSON summary for Step 4
        json_data = {
            'slides': []
        }
        
        for result in results:
            if result.status == "success" and result.red_pixels and result.red_pixels > 0:
                slide_name = Path(result.source_file).stem.replace('_enhanced', '')
                json_data['slides'].append({
                    'slide': slide_name,
                    'red_mask': result.mask_path,
                    'red_pixels': result.red_pixels,
                    'preprocessed_image': result.source_file
                })
        
        # Save JSON file
        import json
        json_path = Path(output_dir) / "red_detections.json"
        with open(json_path, 'w') as f:
            json.dump(json_data, f, indent=2)
        
        logger.info(f"✅ Saved detection summary: {json_path}")
        logger.info(f"✅ Batch complete: {processed}/{len(image_files)} successful")
        logger.info(f"   Total red pixels detected: {total_red_pixels:,}")
        
        return BatchRedDetectionResult(
            total_images=len(image_files),
            processed_images=processed,
            failed_images=failed,
            results=results,
            output_directory=output_dir
        )
    
    def create_visualization(
        self,
        image_path: str,
        mask_path: str,
        output_path: str
    ) -> bool:
        """
        Create visualization with red mask overlaid on original image
        
        Args:
            image_path: Original image path
            mask_path: Red mask path
            output_path: Output visualization path
        """
        try:
            # Load original image and mask
            image = load_image(image_path)
            mask = load_image(mask_path)
            
            if image is None or mask is None:
                return False
            
            # Convert mask to grayscale if needed
            if len(mask.shape) == 3:
                mask = cv2.cvtColor(mask, cv2.COLOR_BGR2GRAY)
            
            # Create red overlay
            overlay = image.copy()
            red_color = np.array([0, 0, 255], dtype=np.uint8)  # BGR format
            overlay[mask > 0] = red_color
            
            # Blend with original
            result = cv2.addWeighted(image, 0.7, overlay, 0.3, 0)
            
            # Save visualization
            success = save_image(result, output_path)
            if success:
                logger.info(f"Visualization saved: {output_path}")
            
            return success
            
        except Exception as e:
            logger.error(f"Visualization creation failed: {e}")
            return False


def main():
    """Command-line interface"""
    parser = argparse.ArgumentParser(description="Detect red error marks in engineering drawings")
    parser.add_argument("input", help="Input preprocessed image or directory")
    parser.add_argument("-o", "--output", help="Output directory for masks")
    parser.add_argument("-c", "--config", default="config/config.yaml", help="Config file")
    parser.add_argument("-v", "--verbose", action="store_true", help="Verbose output")
    parser.add_argument("--visualize", action="store_true", help="Create visualization")
    parser.add_argument("--pattern", default="*_enhanced.png", help="File pattern for batch mode")
    
    args = parser.parse_args()
    
    # Setup logging
    if args.verbose:
        logger.add(sys.stderr, level="DEBUG")
    else:
        logger.add(sys.stderr, level="INFO")
    
    # Initialize detector
    detector = RedMarkDetector(args.config)
    
    input_path = Path(args.input)
    
    if input_path.is_file():
        # Single file mode
        result = detector.detect_red_marks(str(input_path), args.output)
        
        if result.status == "success":
            print(f"✅ Red detection successful")
            print(f"📁 Output: {result.output_dir}")
            print(f"📊 Red pixels detected: {result.red_pixels:,}")
            
            # Create visualization if requested
            if args.visualize and result.mask_path:
                vis_path = str(Path(result.output_dir) / "visualization_red.png")
                detector.create_visualization(str(input_path), result.mask_path, vis_path)
                print(f"🎨 Visualization: {vis_path}")
        else:
            print(f"❌ Red detection failed: {result.error_message}")
    
    elif input_path.is_dir():
        # Batch mode
        result = detector.detect_batch(
            str(input_path),
            args.output,
            args.pattern
        )
        
        print(f"\n✅ Batch red detection complete")
        print(f"📊 Processed: {result.processed_images}/{result.total_images}")
        print(f"📁 Output: {result.output_directory}")
        
        # Show total red pixels
        if result.processed_images > 0:
            total_pixels = sum(r.red_pixels for r in result.results if r.red_pixels)
            print(f"📊 Total red pixels: {total_pixels:,}")
        
        # Create visualizations if requested
        if args.visualize and result.processed_images > 0:
            print(f"\n🎨 Creating visualizations...")
            for res in result.results[:3]:  # First 3 only
                if res.status == "success" and res.mask_path:
                    vis_path = str(Path(res.output_dir) / f"visualization_{Path(res.source_file).stem}.png")
                    detector.create_visualization(res.source_file, res.mask_path, vis_path)
    
    else:
        print(f"❌ Invalid input: {args.input}")
        sys.exit(1)


if __name__ == "__main__":
    main()

#python src\step3_red_detection.py output\preprocessed\2D-QC_T100309-U06-LR-001_SM_With-short-Codes\ -v
