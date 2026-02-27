"""
Step 5B: Selective Smart Cropping
Creates crops ONLY for VLM queue candidates
"""

import os
import sys
import json
import csv
import cv2
import numpy as np
from pathlib import Path
from typing import Dict, List, Optional
from loguru import logger
import yaml
import argparse
from PIL import Image

sys.path.append(str(Path(__file__).parent.parent))
from src.utils.file_utils import create_directory
from src.utils.image_utils import load_image, save_image

# Import text detection if available
try:
    sys.path.append(str(Path(__file__).parent))
    from src.utils.text_detection import TextDetector
    TEXT_DETECTION_AVAILABLE = True
except ImportError:
    TEXT_DETECTION_AVAILABLE = False


class SelectiveCropper:
    """Creates crops only for VLM candidates"""
    
    def __init__(self, config_path: str = "config/config.yaml"):
        """Initialize cropper"""
        self.config = self._load_config(config_path)
        self.setup_logging()
        
        # Text detection (optional)
        self.text_detector = None
        if TEXT_DETECTION_AVAILABLE and self.config.get('text_aware', {}).get('enabled', True):
            self.text_detector = TextDetector(engine='easyocr', languages=['en'])
            logger.info("✅ Text-aware cropping enabled")
    
    def _load_config(self, config_path: str) -> dict:
        """Load cropping configuration"""
        try:
            with open(config_path, 'r') as f:
                full_config = yaml.safe_load(f)
                return full_config.get('routing', {}).get('cropping', {})
        except:
            return {
                'text_aware': {'enabled': True, 'text_padding': 100},
                'adaptive_padding': {'enabled': True, 'base_padding': 300},
                'output_size': 512
            }
    
    def setup_logging(self):
        """Configure logging"""
        logger.add(
            "output/logs/step5b_selective_cropping_{time}.log",
            rotation="10 MB",
            level="DEBUG"
        )
    
    def calculate_text_aware_bbox(
        self,
        cluster_bbox: List[int],
        image: np.ndarray
    ) -> List[int]:
        """
        Calculate bbox that includes cluster + nearby text
        
        Returns:
            [x1, y1, x2, y2]
        """
        
        x, y, w, h = cluster_bbox
        
        if not self.text_detector:
            # Fallback to simple padding
            padding = self.config.get('adaptive_padding', {}).get('base_padding', 300)
            return [
                max(0, x - padding),
                max(0, y - padding),
                min(image.shape[1], x + w + padding),
                min(image.shape[0], y + h + padding)
            ]
        
        try:
            # Find text near cluster
            text_detections = self.text_detector.find_text_near_mark(
                image,
                cluster_bbox,
                search_radius=400,
                max_distance=400,
                min_confidence=0.4
            )
            
            if text_detections:
                logger.debug(f"Found {len(text_detections)} text regions")
                
                # Calculate combined bbox
                text_padding = self.config.get('text_aware', {}).get('text_padding', 100)
                final_bbox = self.text_detector.calculate_text_aware_bbox(
                    cluster_bbox,
                    text_detections,
                    base_padding=text_padding,
                    image_shape=(image.shape[0], image.shape[1])
                )
                
                return final_bbox
            else:
                # No text found, use adaptive padding
                padding = self._calculate_adaptive_padding(cluster_bbox)
                return [
                    max(0, x - padding),
                    max(0, y - padding),
                    min(image.shape[1], x + w + padding),
                    min(image.shape[0], y + h + padding)
                ]
                
        except Exception as e:
            logger.error(f"Text-aware bbox calculation failed: {e}")
            # Fallback
            padding = 300
            return [
                max(0, x - padding),
                max(0, y - padding),
                min(image.shape[1], x + w + padding),
                min(image.shape[0], y + h + padding)
            ]
    
    def _calculate_adaptive_padding(self, bbox: List[int]) -> int:
        """Calculate adaptive padding based on cluster size"""
        
        x, y, w, h = bbox
        area = w * h
        
        padding_config = self.config.get('adaptive_padding', {})
        base_padding = padding_config.get('base_padding', 300)
        small_threshold = padding_config.get('small_threshold', 10000)
        small_boost = padding_config.get('small_cluster_boost', 150)
        
        if area < small_threshold:
            # Small cluster - use more padding
            return base_padding + small_boost
        else:
            return base_padding
    
    def resize_crop(
        self,
        crop: np.ndarray,
        target_size: int = 512,
        maintain_aspect: bool = True
    ) -> np.ndarray:
        """Resize crop to target size"""
        
        if not maintain_aspect:
            crop_pil = Image.fromarray(cv2.cvtColor(crop, cv2.COLOR_BGR2RGB))
            resized = crop_pil.resize((target_size, target_size), Image.LANCZOS)
            return cv2.cvtColor(np.array(resized), cv2.COLOR_RGB2BGR)
        
        h, w = crop.shape[:2]
        scale = target_size / max(w, h)
        new_w = int(w * scale)
        new_h = int(h * scale)
        
        crop_pil = Image.fromarray(cv2.cvtColor(crop, cv2.COLOR_BGR2RGB))
        resized = crop_pil.resize((new_w, new_h), Image.LANCZOS)
        
        # Pad to square
        result = Image.new('RGB', (target_size, target_size), (255, 255, 255))
        paste_x = (target_size - new_w) // 2
        paste_y = (target_size - new_h) // 2
        result.paste(resized, (paste_x, paste_y))
        
        return cv2.cvtColor(np.array(result), cv2.COLOR_RGB2BGR)
    
    def crop_candidate(
        self,
        candidate: Dict,
        image: np.ndarray,
        output_dir: str
    ) -> Optional[str]:
        """
        Crop a single VLM candidate
        
        Returns:
            Path to saved crop or None
        """
        
        cluster_id = candidate['cluster_id']  # Now globally unique!
        bbox = candidate['bbox']
        
        logger.info(f"Cropping {cluster_id}")
        
        try:
            # Calculate text-aware bbox
            crop_bbox = self.calculate_text_aware_bbox(bbox, image)
            
            # Extract crop
            x1, y1, x2, y2 = crop_bbox
            crop = image[y1:y2, x1:x2]
            
            if crop.size == 0:
                logger.error(f"Empty crop for {cluster_id}")
                return None
            
            # Resize
            output_size = self.config.get('output_size', 512)
            maintain_aspect = self.config.get('maintain_aspect_ratio', True)
            resized = self.resize_crop(crop, output_size, maintain_aspect)
            
            # Save with globally unique filename (cluster_id already includes slide_name)
            output_filename = f"{cluster_id}.png"
            output_path = str(Path(output_dir) / output_filename)
            
            success = save_image(resized, output_path)
            
            if success:
                logger.info(f"✅ Saved crop: {output_path}")
                return output_path
            else:
                logger.error(f"Failed to save crop: {cluster_id}")
                return None
                
        except Exception as e:
            logger.error(f"Cropping failed for {cluster_id}: {e}")
            return None
    
    def process_vlm_queue(
        self,
        vlm_queue_json: str,
        images_dir: str,
        output_dir: Optional[str] = None
    ) -> Dict:
        """
        Process VLM queue - create crops
        
        Returns:
            Statistics dictionary
        """
        
        logger.info(f"Processing VLM queue: {vlm_queue_json}")
        
        # Load VLM queue
        with open(vlm_queue_json, 'r') as f:
            vlm_queue = json.load(f)
        
        logger.info(f"VLM queue has {len(vlm_queue)} candidates")
        
        if not vlm_queue:
            logger.warning("VLM queue is empty!")
            return {'total': 0, 'successful': 0, 'failed': 0}
        
        # Setup output directory
        if output_dir is None:
            parent_name = Path(vlm_queue_json).parent.parent.name
            output_dir = f"output/crops/{parent_name}"
        create_directory(output_dir)
        
        # Group by slide
        by_slide = {}
        for candidate in vlm_queue:
            slide = candidate['slide']
            if slide not in by_slide:
                by_slide[slide] = []
            by_slide[slide].append(candidate)
        
        # Process each slide
        successful = 0
        failed = 0
        crop_paths = {}
        
        for slide_name, candidates in by_slide.items():
            logger.info(f"Processing slide {slide_name}: {len(candidates)} candidates")
            
            # Load image
            image_path = Path(images_dir) / f"{slide_name}_enhanced.png"
            if not image_path.exists():
                image_path = Path(images_dir) / f"{slide_name}.png"
            
            if not image_path.exists():
                logger.error(f"Image not found: {image_path}")
                failed += len(candidates)
                continue
            
            image = load_image(str(image_path))
            if image is None:
                logger.error(f"Failed to load image: {image_path}")
                failed += len(candidates)
                continue
            
            # Crop each candidate
            for candidate in candidates:
                crop_path = self.crop_candidate(candidate, image, output_dir)
                
                if crop_path:
                    crop_paths[candidate['cluster_id']] = crop_path
                    successful += 1
                else:
                    failed += 1
        
        # Update candidates.csv with crop paths
        self._update_candidates_csv(vlm_queue_json, crop_paths)
        
        logger.info(f"✅ Cropping complete: {successful}/{len(vlm_queue)} successful")
        
        return {
            'total': len(vlm_queue),
            'successful': successful,
            'failed': failed,
            'output_dir': output_dir
        }
    
    def _update_candidates_csv(self, vlm_queue_json: str, crop_paths: Dict[str, str]):
        """Update candidates.csv with crop paths"""
        
        try:
            csv_path = Path(vlm_queue_json).parent / "candidates.csv"
            
            if not csv_path.exists():
                logger.warning("candidates.csv not found, skipping update")
                return
            
            # Read CSV
            rows = []
            with open(csv_path, 'r', encoding='utf-8') as f:
                reader = csv.DictReader(f)
                fieldnames = reader.fieldnames
                
                for row in reader:
                    cluster_id = row['cluster_id']
                    if cluster_id in crop_paths:
                        row['crop_path'] = crop_paths[cluster_id]
                    rows.append(row)
            
            # Write back
            with open(csv_path, 'w', newline='', encoding='utf-8') as f:
                writer = csv.DictWriter(f, fieldnames=fieldnames)
                writer.writeheader()
                writer.writerows(rows)
            
            logger.info(f"Updated candidates.csv with {len(crop_paths)} crop paths")
            
        except Exception as e:
            logger.error(f"Failed to update CSV: {e}")


def main():
    """Command-line interface"""
    
    parser = argparse.ArgumentParser(description="Selective cropping for VLM candidates only")
    parser.add_argument("vlm_queue", help="Path to vlm_queue.json from Step 5A")
    parser.add_argument("images", help="Directory with preprocessed images")
    parser.add_argument("-o", "--output", help="Output directory for crops")
    parser.add_argument("-c", "--config", default="config/config.yaml", help="Config file")
    parser.add_argument("-v", "--verbose", action="store_true", help="Verbose output")
    
    args = parser.parse_args()
    
    # Setup logging
    if args.verbose:
        logger.add(sys.stderr, level="DEBUG")
    else:
        logger.add(sys.stderr, level="INFO")
    
    # Initialize cropper
    cropper = SelectiveCropper(args.config)
    
    # Process
    stats = cropper.process_vlm_queue(
        args.vlm_queue,
        args.images,
        args.output
    )
    
    # Print summary
    print(f"\n✅ Selective cropping complete")
    print(f"📊 Total VLM candidates: {stats['total']}")
    print(f"✅ Successfully cropped: {stats['successful']}")
    print(f"❌ Failed: {stats['failed']}")
    print(f"📁 Output: {stats['output_dir']}")
    
    if stats['successful'] > 0:
        print(f"\n🎯 Ready for VLM classification!")
        print(f"   Next: Run Step 6 with vlm_queue.json")


if __name__ == "__main__":
    main()

#python src/step5b_smart_cropping.py output/routing/2D-QC_T100309-U06-LR-001_SM_With-short-Codes/vlm_queue.json output/preprocessed/2D-QC_T100309-U06-LR-001_SM_With-short-Codes -v