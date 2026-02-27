"""
Text Detection Utility
Detects text near marks using OCR for text-aware cropping
"""

import cv2
import numpy as np
from typing import List, Tuple, Dict, Optional
from loguru import logger

# Try to import OCR libraries
try:
    import easyocr
    EASYOCR_AVAILABLE = True
except ImportError:
    EASYOCR_AVAILABLE = False
    logger.warning("EasyOCR not available. Install with: pip install easyocr")

try:
    import pytesseract
    TESSERACT_AVAILABLE = True
except ImportError:
    TESSERACT_AVAILABLE = False


class TextDetector:
    """Detects text in images using OCR"""
    
    def __init__(self, engine: str = 'easyocr', languages: List[str] = ['en']):
        """
        Initialize text detector
        
        Args:
            engine: 'easyocr' or 'tesseract'
            languages: List of language codes
        """
        self.engine = engine
        self.languages = languages
        self.reader = None
        
        if engine == 'easyocr' and EASYOCR_AVAILABLE:
            try:
                self.reader = easyocr.Reader(languages, gpu=False)
                logger.info("EasyOCR initialized successfully")
            except Exception as e:
                logger.error(f"Failed to initialize EasyOCR: {e}")
        elif engine == 'tesseract' and not TESSERACT_AVAILABLE:
            logger.warning("Tesseract not available")
    
    def detect_text_easyocr(
        self,
        image: np.ndarray,
        min_confidence: float = 0.4
    ) -> List[Dict]:
        """
        Detect text using EasyOCR
        
        Returns:
            List of dicts with keys: bbox, text, confidence
        """
        if self.reader is None:
            return []
        
        try:
            results = self.reader.readtext(image)
            
            detections = []
            for bbox, text, confidence in results:
                if confidence >= min_confidence:
                    # Convert bbox format
                    bbox_array = np.array(bbox, dtype=np.int32)
                    x_min = int(bbox_array[:, 0].min())
                    y_min = int(bbox_array[:, 1].min())
                    x_max = int(bbox_array[:, 0].max())
                    y_max = int(bbox_array[:, 1].max())
                    
                    detections.append({
                        'bbox': [x_min, y_min, x_max, y_max],
                        'text': text,
                        'confidence': float(confidence)
                    })
            
            logger.debug(f"EasyOCR detected {len(detections)} text regions")
            return detections
            
        except Exception as e:
            logger.error(f"EasyOCR detection failed: {e}")
            return []
    
    def detect_text_tesseract(
        self,
        image: np.ndarray,
        min_confidence: float = 40
    ) -> List[Dict]:
        """
        Detect text using Tesseract OCR
        
        Returns:
            List of dicts with keys: bbox, text, confidence
        """
        if not TESSERACT_AVAILABLE:
            return []
        
        try:
            # Run OCR
            data = pytesseract.image_to_data(
                image,
                output_type=pytesseract.Output.DICT
            )
            
            detections = []
            n_boxes = len(data['text'])
            
            for i in range(n_boxes):
                confidence = float(data['conf'][i])
                text = data['text'][i].strip()
                
                if confidence >= min_confidence and text:
                    x = data['left'][i]
                    y = data['top'][i]
                    w = data['width'][i]
                    h = data['height'][i]
                    
                    detections.append({
                        'bbox': [x, y, x + w, y + h],
                        'text': text,
                        'confidence': confidence / 100.0  # Normalize to 0-1
                    })
            
            logger.debug(f"Tesseract detected {len(detections)} text regions")
            return detections
            
        except Exception as e:
            logger.error(f"Tesseract detection failed: {e}")
            return []
    
    def detect_text(
        self,
        image: np.ndarray,
        min_confidence: float = 0.4
    ) -> List[Dict]:
        """
        Detect text using configured engine
        
        Args:
            image: Image as numpy array
            min_confidence: Minimum confidence threshold
        
        Returns:
            List of text detections
        """
        if self.engine == 'easyocr':
            return self.detect_text_easyocr(image, min_confidence)
        elif self.engine == 'tesseract':
            return self.detect_text_tesseract(image, min_confidence * 100)
        else:
            logger.warning(f"Unknown OCR engine: {self.engine}")
            return []
    
    def find_text_near_mark(
        self,
        image: np.ndarray,
        mark_bbox: List[int],
        search_radius: int = 350,
        max_distance: int = 280,
        min_confidence: float = 0.4
    ) -> List[Dict]:
        """
        Find text near a mark
        
        Args:
            image: Full image
            mark_bbox: Mark bounding box [x, y, w, h]
            search_radius: Pixels to search around mark
            max_distance: Maximum distance to consider text relevant
            min_confidence: Minimum OCR confidence
        
        Returns:
            List of relevant text detections
        """
        x, y, w, h = mark_bbox
        img_h, img_w = image.shape[:2]
        
        # Calculate mark center
        mark_cx = x + w // 2
        mark_cy = y + h // 2
        
        # Define search region
        search_x1 = max(0, x - search_radius)
        search_y1 = max(0, y - search_radius)
        search_x2 = min(img_w, x + w + search_radius)
        search_y2 = min(img_h, y + h + search_radius)
        
        # Extract search region
        search_region = image[search_y1:search_y2, search_x1:search_x2]
        
        logger.debug(f"Searching for text in region: [{search_x1}, {search_y1}, {search_x2}, {search_y2}]")
        
        # Detect text in search region
        text_detections = self.detect_text(search_region, min_confidence)
        
        # Adjust coordinates back to full image space
        for detection in text_detections:
            bbox = detection['bbox']
            detection['bbox'] = [
                bbox[0] + search_x1,
                bbox[1] + search_y1,
                bbox[2] + search_x1,
                bbox[3] + search_y1
            ]
        
        # Filter by distance to mark
        relevant_texts = []
        for detection in text_detections:
            # Calculate text center
            text_bbox = detection['bbox']
            text_cx = (text_bbox[0] + text_bbox[2]) // 2
            text_cy = (text_bbox[1] + text_bbox[3]) // 2
            
            # Calculate distance
            distance = np.sqrt((mark_cx - text_cx)**2 + (mark_cy - text_cy)**2)
            
            if distance <= max_distance:
                detection['distance_to_mark'] = float(distance)
                relevant_texts.append(detection)
        
        logger.debug(f"Found {len(relevant_texts)} relevant text regions near mark")
        return relevant_texts
    
    def calculate_text_aware_bbox(
        self,
        mark_bbox: List[int],
        text_detections: List[Dict],
        base_padding: int = 100,
        image_shape: Tuple[int, int] = None
    ) -> List[int]:
        """
        Calculate bounding box that includes mark and all detected text
        
        Args:
            mark_bbox: [x, y, w, h]
            text_detections: List of text detection dicts
            base_padding: Additional padding around combined bbox
            image_shape: (height, width) for clamping
        
        Returns:
            [x1, y1, x2, y2]
        """
        x, y, w, h = mark_bbox
        
        # Start with mark bbox
        all_x1 = [x]
        all_y1 = [y]
        all_x2 = [x + w]
        all_y2 = [y + h]
        
        # Add all text bboxes
        for detection in text_detections:
            text_bbox = detection['bbox']
            all_x1.append(text_bbox[0])
            all_y1.append(text_bbox[1])
            all_x2.append(text_bbox[2])
            all_y2.append(text_bbox[3])
        
        # Calculate combined bbox
        combined_x1 = min(all_x1)
        combined_y1 = min(all_y1)
        combined_x2 = max(all_x2)
        combined_y2 = max(all_y2)
        
        # Add padding
        final_x1 = combined_x1 - base_padding
        final_y1 = combined_y1 - base_padding
        final_x2 = combined_x2 + base_padding
        final_y2 = combined_y2 + base_padding
        
        # Clamp to image boundaries
        if image_shape:
            img_h, img_w = image_shape
            final_x1 = max(0, final_x1)
            final_y1 = max(0, final_y1)
            final_x2 = min(img_w, final_x2)
            final_y2 = min(img_h, final_y2)
        
        logger.debug(f"Text-aware bbox: [{final_x1}, {final_y1}, {final_x2}, {final_y2}]")
        return [int(final_x1), int(final_y1), int(final_x2), int(final_y2)]
    
    def visualize_text_detections(
        self,
        image: np.ndarray,
        mark_bbox: List[int],
        text_detections: List[Dict],
        final_bbox: List[int]
    ) -> np.ndarray:
        """
        Create visualization of text detections
        
        Args:
            image: Original image
            mark_bbox: Mark bounding box [x, y, w, h]
            text_detections: List of text detections
            final_bbox: Final crop bbox [x1, y1, x2, y2]
        
        Returns:
            Annotated image
        """
        vis_image = image.copy()
        
        # Draw mark bbox (red)
        x, y, w, h = mark_bbox
        cv2.rectangle(vis_image, (x, y), (x+w, y+h), (0, 0, 255), 3)
        cv2.putText(vis_image, "MARK", (x, y-10), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)
        
        # Draw text detections (blue)
        for i, detection in enumerate(text_detections):
            bbox = detection['bbox']
            x1, y1, x2, y2 = bbox
            cv2.rectangle(vis_image, (x1, y1), (x2, y2), (255, 0, 0), 2)
            
            # Draw text label
            label = f"{detection['text'][:15]} ({detection['confidence']:.2f})"
            cv2.putText(vis_image, label, (x1, y1-5), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 0, 0), 1)
        
        # Draw final crop bbox (green)
        x1, y1, x2, y2 = final_bbox
        cv2.rectangle(vis_image, (x1, y1), (x2, y2), (0, 255, 0), 3)
        cv2.putText(vis_image, "CROP", (x1, y1-10), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
        
        return vis_image