"""
Crop Quality Assessment
Evaluates quality of cropped images
"""

import cv2
import numpy as np
from typing import Dict, Tuple
from loguru import logger


class CropQualityAssessor:
    """Assesses quality of cropped images"""
    
    def __init__(self, config: Dict = None):
        """Initialize quality assessor with configuration"""
        self.config = config or {}
        self.weights = self.config.get('metrics', {
            'white_space_ratio': 0.3,
            'content_density': 0.25,
            'text_present': 0.25,
            'contrast': 0.2
        })
    
    def calculate_white_space_ratio(
        self,
        image: np.ndarray,
        threshold: int = 250
    ) -> float:
        """
        Calculate ratio of white/empty space in image
        
        Lower is better (less wasted space)
        
        Args:
            image: Image as numpy array
            threshold: Pixel value considered "white" (0-255)
        
        Returns:
            Ratio of white pixels (0-1)
        """
        if len(image.shape) == 3:
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        else:
            gray = image
        
        # Count white pixels
        white_pixels = np.sum(gray >= threshold)
        total_pixels = gray.size
        
        ratio = white_pixels / total_pixels
        
        logger.debug(f"White space ratio: {ratio:.3f}")
        return ratio
    
    def calculate_content_density(self, image: np.ndarray) -> float:
        """
        Calculate density of content in image
        
        Higher is better (more information per pixel)
        
        Args:
            image: Image as numpy array
        
        Returns:
            Content density score (0-1)
        """
        if len(image.shape) == 3:
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        else:
            gray = image
        
        # Calculate edge density as proxy for content
        edges = cv2.Canny(gray, 50, 150)
        edge_pixels = np.sum(edges > 0)
        total_pixels = edges.size
        
        density = edge_pixels / total_pixels
        
        # Normalize to 0-1 range (typical edge density is 0.05-0.20)
        normalized_density = min(density / 0.20, 1.0)
        
        logger.debug(f"Content density: {normalized_density:.3f}")
        return normalized_density
    
    def detect_text_presence(self, image: np.ndarray) -> Tuple[bool, float]:
        """
        Detect if text is present in image
        
        Args:
            image: Image as numpy array
        
        Returns:
            (text_present, confidence)
        """
        if len(image.shape) == 3:
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        else:
            gray = image
        
        # Use contour analysis to detect text-like regions
        # Text typically has many small, closely-spaced contours
        
        # Threshold image
        _, binary = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
        
        # Find contours
        contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        
        # Count small contours (typical of text)
        text_like_contours = 0
        for contour in contours:
            area = cv2.contourArea(contour)
            if 20 < area < 500:  # Typical character size
                text_like_contours += 1
        
        # Calculate confidence
        confidence = min(text_like_contours / 20.0, 1.0)
        text_present = text_like_contours > 5
        
        logger.debug(f"Text presence: {text_present} (confidence: {confidence:.3f})")
        return text_present, confidence
    
    def calculate_contrast(self, image: np.ndarray) -> float:
        """
        Calculate image contrast
        
        Higher is better (easier to see marks and text)
        
        Args:
            image: Image as numpy array
        
        Returns:
            Contrast score (0-1)
        """
        if len(image.shape) == 3:
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        else:
            gray = image
        
        # Calculate standard deviation as measure of contrast
        std_dev = np.std(gray)
        
        # Normalize (typical range 0-80, good contrast > 40)
        normalized_contrast = min(std_dev / 80.0, 1.0)
        
        logger.debug(f"Contrast: {normalized_contrast:.3f}")
        return normalized_contrast
    
    def calculate_blur_score(self, image: np.ndarray) -> float:
        """
        Calculate blur/sharpness score
        
        Higher is better (sharper image)
        
        Args:
            image: Image as numpy array
        
        Returns:
            Sharpness score (0-1)
        """
        if len(image.shape) == 3:
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        else:
            gray = image
        
        # Calculate Laplacian variance (measure of sharpness)
        laplacian_var = cv2.Laplacian(gray, cv2.CV_64F).var()
        
        # Normalize (typical range 0-1000, sharp > 100)
        normalized_sharpness = min(laplacian_var / 1000.0, 1.0)
        
        logger.debug(f"Sharpness: {normalized_sharpness:.3f}")
        return normalized_sharpness
    
    def assess_quality(self, image: np.ndarray) -> Tuple[float, Dict]:
        """
        Comprehensive quality assessment
        
        Args:
            image: Image as numpy array
        
        Returns:
            (overall_score, metrics_dict)
        """
        logger.debug("Assessing crop quality...")
        
        # Calculate individual metrics
        white_space = self.calculate_white_space_ratio(image)
        content_density = self.calculate_content_density(image)
        text_present, text_confidence = self.detect_text_presence(image)
        contrast = self.calculate_contrast(image)
        sharpness = self.calculate_blur_score(image)
        
        # Invert white space (less is better)
        white_space_score = 1.0 - white_space
        
        # Calculate weighted overall score
        overall_score = (
            white_space_score * self.weights['white_space_ratio'] +
            content_density * self.weights['content_density'] +
            text_confidence * self.weights['text_present'] +
            contrast * self.weights['contrast']
        )
        
        # Scale to 0-100
        overall_score = overall_score * 100
        
        metrics = {
            'overall_score': round(overall_score, 2),
            'white_space_ratio': round(white_space, 3),
            'white_space_score': round(white_space_score, 3),
            'content_density': round(content_density, 3),
            'text_present': text_present,
            'text_confidence': round(text_confidence, 3),
            'contrast': round(contrast, 3),
            'sharpness': round(sharpness, 3)
        }
        
        logger.info(f"Quality score: {overall_score:.1f}/100")
        
        return overall_score, metrics
    
    def is_quality_acceptable(
        self,
        quality_score: float,
        min_threshold: float = 30.0
    ) -> bool:
        """
        Check if quality meets minimum threshold
        
        Args:
            quality_score: Overall quality score (0-100)
            min_threshold: Minimum acceptable score
        
        Returns:
            True if quality is acceptable
        """
        return quality_score >= min_threshold
    
    def get_quality_category(self, quality_score: float) -> str:
        """
        Categorize quality score
        
        Args:
            quality_score: Overall quality score (0-100)
        
        Returns:
            Category string
        """
        if quality_score >= 75:
            return "excellent"
        elif quality_score >= 60:
            return "good"
        elif quality_score >= 40:
            return "acceptable"
        elif quality_score >= 25:
            return "poor"
        else:
            return "very_poor"