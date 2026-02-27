"""
Step 5: Intelligent Routing System
Clusters marks, detects text, makes routing decisions, generates CSV
"""

import os
import sys
import json
import csv
import cv2
import numpy as np
from pathlib import Path
from typing import Dict, List, Optional, Tuple
from dataclasses import dataclass, asdict
from loguru import logger
import yaml
import argparse

# Add parent to path
sys.path.append(str(Path(__file__).parent.parent))

from src.utils.file_utils import create_directory, validate_file_exists
from src.utils.image_utils import load_image

# Import new utilities
sys.path.append(str(Path(__file__).parent))
from src.utils.clustering import MarkClusterer
from src.utils.routing import ClusterRouter

# Try to import text detection (optional)
try:
    from src.utils.text_detection import TextDetector
    TEXT_DETECTION_AVAILABLE = True
except ImportError:
    logger.warning("Text detection not available - install easyocr")
    TEXT_DETECTION_AVAILABLE = False

# Try to import quality assessment (optional)
try:
    from src.utils.crop_quality import CropQualityAssessor
    QUALITY_ASSESSMENT_AVAILABLE = True
except ImportError:
    logger.warning("Quality assessment not available")
    QUALITY_ASSESSMENT_AVAILABLE = False


@dataclass
class ClusterCandidate:
    """Cluster with routing decision"""
    cluster_id: str
    slide: str
    mark_ids: List[str]
    mark_count: int
    bbox_x: int
    bbox_y: int
    bbox_w: int
    bbox_h: int
    center_x: int
    center_y: int
    area: int
    quality_score: float
    has_text: bool
    text_confidence: float
    text_preview: str
    route: str  # SKIP, MERGE, VLM
    route_reason: str
    crop_path: str
    vlm_status: str  # pending, completed, failed, skipped


class IntelligentRouter:
    """Routes mark clusters to appropriate processing pipeline"""
    
    def __init__(self, config_path: str = "config/config.yaml"):
        """Initialize router with configuration"""
        self.config = self._load_config(config_path)
        self.setup_logging()
        
        # Initialize components
        clustering_config = self.config.get('clustering', {})
        self.clusterer = MarkClusterer(
            radius=clustering_config.get('radius', 350),
            min_samples=clustering_config.get('min_samples', 1)
        )
        
        routing_rules = self.config.get('rules', {})
        quality_config = self.config.get('quality', {})
        router_config = {**routing_rules, **quality_config}
        self.router = ClusterRouter(router_config)
        
        # Text detection (optional)
        self.text_detector = None
        if TEXT_DETECTION_AVAILABLE and self.config.get('text_detection', {}).get('enabled', True):
            text_config = self.config.get('text_detection', {})
            self.text_detector = TextDetector(
                engine=text_config.get('ocr_engine', 'easyocr'),
                languages=text_config.get('ocr_language', ['en'])
            )
            logger.info("✅ Text detection enabled")
        
        # Quality assessment (optional)
        self.quality_assessor = None
        if QUALITY_ASSESSMENT_AVAILABLE:
            self.quality_assessor = CropQualityAssessor()
            logger.info("✅ Quality assessment enabled")
    
    def _load_config(self, config_path: str) -> dict:
        """Load routing configuration"""
        try:
            with open(config_path, 'r') as f:
                full_config = yaml.safe_load(f)
                return full_config.get('routing', {})
        except Exception as e:
            logger.warning(f"Could not load config: {e}, using defaults")
            return self._get_default_config()
    
    def _get_default_config(self) -> dict:
        """Get default configuration"""
        return {
            'clustering': {'radius': 350, 'min_samples': 1},
            'text_detection': {'enabled': True, 'search_radius': 400, 'min_confidence': 0.4},
            'quality': {'min_quality_threshold': 40, 'vlm_quality_threshold': 50},
            'rules': {'min_area': 5000, 'merge_distance_threshold': 200}
        }
    
    def setup_logging(self):
        """Configure logging"""
        logger.add(
            "output/logs/step5_routing_{time}.log",
            rotation="10 MB",
            level="DEBUG"
        )
    
    def assess_cluster_quality(
        self,
        cluster: Dict,
        image: np.ndarray
    ) -> float:
        """Assess quality of cluster region"""
        
        if not self.quality_assessor:
            # Fallback simple quality score
            return 50.0 + (cluster['mark_count'] * 5)
        
        try:
            x, y, w, h = cluster['bbox']
            
            # Add padding for assessment
            pad = 50
            x1 = max(0, x - pad)
            y1 = max(0, y - pad)
            x2 = min(image.shape[1], x + w + pad)
            y2 = min(image.shape[0], y + h + pad)
            
            # Extract region
            region = image[y1:y2, x1:x2]
            
            if region.size == 0:
                return 30.0
            
            # Assess quality
            score, _ = self.quality_assessor.assess_quality(region)
            return score
            
        except Exception as e:
            logger.error(f"Quality assessment failed: {e}")
            return 50.0
    
    def detect_text_near_cluster(
        self,
        cluster: Dict,
        image: np.ndarray
    ) -> Tuple[bool, float, str]:
        """
        Detect text near cluster
        
        Returns:
            (has_text, confidence, preview)
        """
        
        if not self.text_detector:
            return False, 0.0, ""
        
        try:
            text_config = self.config.get('text_detection', {})
            search_radius = text_config.get('search_radius', 400)
            min_confidence = text_config.get('min_confidence', 0.4)
            
            # Use cluster center as mark position
            cx, cy = cluster['center']
            fake_bbox = [cx - 10, cy - 10, 20, 20]  # Small bbox at center
            
            # Find text near cluster
            text_detections = self.text_detector.find_text_near_mark(
                image,
                fake_bbox,
                search_radius=search_radius,
                max_distance=search_radius,
                min_confidence=min_confidence
            )
            
            if not text_detections:
                return False, 0.0, ""
            
            # Get highest confidence text
            best_text = max(text_detections, key=lambda t: t['confidence'])
            
            # Create preview (first 50 chars)
            preview = best_text['text'][:50]
            
            # Average confidence
            avg_confidence = np.mean([t['confidence'] for t in text_detections])
            
            logger.debug(f"Found {len(text_detections)} text regions near cluster, preview: {preview}")
            
            return True, float(avg_confidence), preview
            
        except Exception as e:
            logger.error(f"Text detection failed: {e}")
            return False, 0.0, ""
    
    def process_slide(
        self,
        slide_name: str,
        detections: Dict,
        image_path: str
    ) -> List[ClusterCandidate]:
        """
        Process a single slide
        
        Args:
            slide_name: Name of slide
            detections: Detection data from Step 4
            image_path: Path to preprocessed image
        
        Returns:
            List of ClusterCandidate objects
        """
        
        logger.info(f"Processing slide: {slide_name}")
        
        # Load image
        image = load_image(image_path)
        if image is None:
            logger.error(f"Failed to load image: {image_path}")
            return []
        
        # Get red marks
        red_marks = detections.get('red_marks', [])
        if not red_marks:
            logger.warning(f"No red marks found in {slide_name}")
            return []
        
        logger.info(f"Processing {len(red_marks)} red marks")
        
        # Step 1: Cluster marks (pass slide_name for globally unique IDs)
        clusters = self.clusterer.cluster_marks(red_marks, slide_name)
        logger.info(f"Created {len(clusters)} clusters")
        
        # Step 2: Process each cluster
        candidates = []
        
        for cluster in clusters:
            # Assess quality
            quality_score = self.assess_cluster_quality(cluster, image)
            
            # Detect text
            has_text, text_conf, text_preview = self.detect_text_near_cluster(cluster, image)
            
            # Make routing decision
            route, reason = self.router.route_cluster(
                cluster,
                quality_score,
                has_text,
                text_conf,
                clusters  # For duplicate detection
            )
            
            # Store route in cluster for duplicate detection
            cluster['route'] = route
            
            # Create candidate
            bbox = cluster['bbox']
            center = cluster['center']
            
            candidate = ClusterCandidate(
                cluster_id=cluster['cluster_id'],
                slide=slide_name,
                mark_ids=cluster['mark_ids'],
                mark_count=cluster['mark_count'],
                bbox_x=bbox[0],
                bbox_y=bbox[1],
                bbox_w=bbox[2],
                bbox_h=bbox[3],
                center_x=center[0],
                center_y=center[1],
                area=cluster['area'],
                quality_score=round(quality_score, 2),
                has_text=has_text,
                text_confidence=round(text_conf, 2),
                text_preview=text_preview,
                route=route,
                route_reason=reason,
                crop_path="",
                vlm_status="pending" if route == "VLM" else "skipped"
            )
            
            candidates.append(candidate)
            
            logger.debug(f"{candidate.cluster_id}: {route} - {reason}")
        
        # Log statistics
        vlm_count = sum(1 for c in candidates if c.route == 'VLM')
        skip_count = sum(1 for c in candidates if c.route == 'SKIP')
        merge_count = sum(1 for c in candidates if c.route == 'MERGE')
        
        logger.info(f"✅ {slide_name}: {vlm_count} VLM, {skip_count} SKIP, {merge_count} MERGE")
        
        return candidates
    
    def process_batch(
        self,
        detections_json: str,
        images_dir: str,
        output_dir: Optional[str] = None
    ) -> Tuple[List[ClusterCandidate], Dict]:
        """
        Process all slides
        
        Returns:
            (all_candidates, statistics)
        """
        
        logger.info(f"Batch routing from: {detections_json}")
        
        # Load detections
        with open(detections_json, 'r') as f:
            all_detections = json.load(f)
        
        logger.info(f"Loaded detections for {len(all_detections)} slides")
        
        # Setup output directory
        if output_dir is None:
            parent_name = Path(detections_json).parent.name
            output_dir = f"output/routing/{parent_name}"
        create_directory(output_dir)
        
        # Process each slide
        all_candidates = []
        
        for slide_name, detections in all_detections.items():
            # Find image
            image_path = Path(images_dir) / f"{slide_name}_enhanced.png"
            if not image_path.exists():
                image_path = Path(images_dir) / f"{slide_name}.png"
            
            if not image_path.exists():
                logger.warning(f"Image not found: {image_path}")
                continue
            
            # Process slide
            candidates = self.process_slide(slide_name, detections, str(image_path))
            all_candidates.extend(candidates)
        
        # Calculate statistics
        stats = self._calculate_statistics(all_candidates)
        
        # Save outputs
        csv_path = str(Path(output_dir) / "candidates.csv")
        self.save_candidates_csv(all_candidates, csv_path)
        
        vlm_queue_path = str(Path(output_dir) / "vlm_queue.json")
        self.save_vlm_queue(all_candidates, vlm_queue_path)
        
        report_path = str(Path(output_dir) / "routing_report.json")
        self.save_routing_report(stats, report_path)
        
        logger.info(f"✅ Routing complete: {stats['total_candidates']} clusters, {stats['vlm_candidates']} → VLM")
        
        return all_candidates, stats
    
    def _calculate_statistics(self, candidates: List[ClusterCandidate]) -> Dict:
        """Calculate routing statistics"""
        
        total = len(candidates)
        vlm = sum(1 for c in candidates if c.route == 'VLM')
        skip = sum(1 for c in candidates if c.route == 'SKIP')
        merge = sum(1 for c in candidates if c.route == 'MERGE')
        
        with_text = sum(1 for c in candidates if c.has_text)
        
        stats = {
            'total_candidates': total,
            'vlm_candidates': vlm,
            'skipped_candidates': skip,
            'merged_candidates': merge,
            'vlm_percentage': round(vlm / total * 100, 1) if total > 0 else 0,
            'candidates_with_text': with_text,
            'text_percentage': round(with_text / total * 100, 1) if total > 0 else 0,
            'avg_quality_score': round(np.mean([c.quality_score for c in candidates]), 2) if candidates else 0,
            'avg_marks_per_cluster': round(np.mean([c.mark_count for c in candidates]), 2) if candidates else 0
        }
        
        return stats
    
    def save_candidates_csv(self, candidates: List[ClusterCandidate], output_path: str):
        """Save candidates to CSV"""
        
        try:
            with open(output_path, 'w', newline='', encoding='utf-8') as f:
                if not candidates:
                    return
                
                # Get fieldnames from dataclass
                fieldnames = list(asdict(candidates[0]).keys())
                
                # Convert mark_ids list to string
                writer = csv.DictWriter(f, fieldnames=fieldnames)
                writer.writeheader()
                
                for candidate in candidates:
                    row = asdict(candidate)
                    row['mark_ids'] = ','.join(row['mark_ids'])
                    writer.writerow(row)
            
            logger.info(f"Saved candidates CSV: {output_path}")
            
        except Exception as e:
            logger.error(f"Failed to save CSV: {e}")
    
    def save_vlm_queue(self, candidates: List[ClusterCandidate], output_path: str):
        """Save VLM queue JSON"""
        
        try:
            vlm_candidates = [c for c in candidates if c.route == 'VLM']
            
            queue = []
            for candidate in vlm_candidates:
                queue.append({
                    'cluster_id': candidate.cluster_id,
                    'slide': candidate.slide,
                    'bbox': [candidate.bbox_x, candidate.bbox_y, candidate.bbox_w, candidate.bbox_h],
                    'quality_score': candidate.quality_score,
                    'has_text': candidate.has_text,
                    'text_preview': candidate.text_preview
                })
            
            with open(output_path, 'w') as f:
                json.dump(queue, f, indent=2)
            
            logger.info(f"Saved VLM queue: {output_path} ({len(queue)} items)")
            
        except Exception as e:
            logger.error(f"Failed to save VLM queue: {e}")
    
    def save_routing_report(self, stats: Dict, output_path: str):
        """Save routing report"""
        
        try:
            with open(output_path, 'w') as f:
                json.dump(stats, f, indent=2)
            
            logger.info(f"Saved routing report: {output_path}")
            
        except Exception as e:
            logger.error(f"Failed to save report: {e}")


def main():
    """Command-line interface"""
    
    parser = argparse.ArgumentParser(description="Intelligent routing system for mark clusters")
    parser.add_argument("detections", help="Path to red_detections.json from Step 4")
    parser.add_argument("images", help="Directory with preprocessed images")
    parser.add_argument("-o", "--output", help="Output directory for routing results")
    parser.add_argument("-c", "--config", default="config/config.yaml", help="Config file")
    parser.add_argument("-v", "--verbose", action="store_true", help="Verbose output")
    
    args = parser.parse_args()
    
    # Setup logging
    if args.verbose:
        logger.add(sys.stderr, level="DEBUG")
    else:
        logger.add(sys.stderr, level="INFO")
    
    # Initialize router
    router = IntelligentRouter(args.config)
    
    # Process
    candidates, stats = router.process_batch(
        args.detections,
        args.images,
        args.output
    )
    
    # Print summary
    print(f"\n✅ Intelligent routing complete")
    print(f"📊 Total clusters: {stats['total_candidates']}")
    print(f"🎯 Routed to VLM: {stats['vlm_candidates']} ({stats['vlm_percentage']}%)")
    print(f"⏭️  Skipped: {stats['skipped_candidates']}")
    print(f"🔗 Merged: {stats['merged_candidates']}")
    print(f"📝 With text: {stats['candidates_with_text']} ({stats['text_percentage']}%)")
    print(f"📈 Avg quality: {stats['avg_quality_score']}/100")
    
    # Efficiency gain
    original_count = sum(c.mark_count for c in candidates)
    reduction = round((1 - stats['vlm_candidates'] / original_count) * 100, 1) if original_count > 0 else 0
    print(f"\n💰 Efficiency gain: {reduction}% reduction")
    print(f"   ({original_count} marks → {stats['vlm_candidates']} VLM calls)")


if __name__ == "__main__":
    main()

#python src/step5_routing.py output/detections/2D-QC_T100309-U06-LR-001_SM_With-short-Codes/red_detections.json output/preprocessed/2D-QC_T100309-U06-LR-001_SM_With-short-Codes -v