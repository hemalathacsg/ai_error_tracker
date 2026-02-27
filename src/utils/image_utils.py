"""
Image Utilities for CAD Error Extraction
Handles image processing, enhancement, and validation
"""

import cv2
import numpy as np
from PIL import Image, ImageEnhance, ImageFilter
from pathlib import Path
from typing import Tuple, Optional
from loguru import logger


def load_image(image_path: str) -> Optional[np.ndarray]:
    """Load image using OpenCV"""
    try:
        img = cv2.imread(image_path)
        if img is None:
            logger.error(f"Failed to load image: {image_path}")
            return None
        logger.debug(f"Loaded image: {image_path}, Shape: {img.shape}")
        return img
    except Exception as e:
        logger.error(f"Error loading image {image_path}: {e}")
        return None


def load_image_pil(image_path: str) -> Optional[Image.Image]:
    """Load image using PIL"""
    try:
        img = Image.open(image_path)
        logger.debug(f"Loaded image (PIL): {image_path}, Size: {img.size}, Mode: {img.mode}")
        return img
    except Exception as e:
        logger.error(f"Error loading image {image_path}: {e}")
        return None


def save_image(image: np.ndarray, output_path: str, quality: int = 95) -> bool:
    """Save image using OpenCV"""
    try:
        # Ensure directory exists
        Path(output_path).parent.mkdir(parents=True, exist_ok=True)
        
        # Set compression parameters based on format
        ext = Path(output_path).suffix.lower()
        if ext in ['.jpg', '.jpeg']:
            params = [cv2.IMWRITE_JPEG_QUALITY, quality]
        elif ext == '.png':
            params = [cv2.IMWRITE_PNG_COMPRESSION, 3]  # 0-9, lower = less compression
        else:
            params = []
        
        success = cv2.imwrite(output_path, image, params)
        if success:
            logger.debug(f"Saved image: {output_path}")
        else:
            logger.error(f"Failed to save image: {output_path}")
        return success
    except Exception as e:
        logger.error(f"Error saving image {output_path}: {e}")
        return False


def save_image_pil(image: Image.Image, output_path: str, quality: int = 95) -> bool:
    """Save image using PIL"""
    try:
        # Ensure directory exists
        Path(output_path).parent.mkdir(parents=True, exist_ok=True)
        
        # Convert to RGB if necessary (for JPEG)
        ext = Path(output_path).suffix.lower()
        if ext in ['.jpg', '.jpeg'] and image.mode in ['RGBA', 'P']:
            image = image.convert('RGB')
        
        # Save with appropriate settings
        if ext in ['.jpg', '.jpeg']:
            image.save(output_path, quality=quality, optimize=True)
        elif ext == '.png':
            image.save(output_path, optimize=True)
        else:
            image.save(output_path)
        
        logger.debug(f"Saved image (PIL): {output_path}")
        return True
    except Exception as e:
        logger.error(f"Error saving image {output_path}: {e}")
        return False


def get_image_dimensions(image_path: str) -> Optional[Tuple[int, int]]:
    """Get image width and height without loading full image"""
    try:
        with Image.open(image_path) as img:
            return img.size  # (width, height)
    except Exception as e:
        logger.error(f"Error getting dimensions for {image_path}: {e}")
        return None


def resize_image(
    image: Image.Image,
    max_dimension: int,
    min_dimension: int = 0
) -> Image.Image:
    """Resize image while maintaining aspect ratio"""
    width, height = image.size
    
    # Check if resize is needed
    current_max = max(width, height)
    current_min = min(width, height)
    
    if current_max <= max_dimension and current_min >= min_dimension:
        return image
    
    # Calculate new dimensions
    if current_max > max_dimension:
        # Scale down
        scale = max_dimension / current_max
    elif current_min < min_dimension:
        # Scale up
        scale = min_dimension / current_min
    else:
        return image
    
    new_width = int(width * scale)
    new_height = int(height * scale)
    
    # Use high-quality resampling
    resized = image.resize((new_width, new_height), Image.Resampling.LANCZOS)
    logger.debug(f"Resized image from {width}x{height} to {new_width}x{new_height}")
    
    return resized


def enhance_image(
    image: Image.Image,
    contrast_factor: float = 1.2,
    sharpness_factor: float = 1.3,
    brightness_factor: float = 1.0
) -> Image.Image:
    """Enhance image quality for better mark-up detection"""
    try:
        # Enhance contrast
        if contrast_factor != 1.0:
            enhancer = ImageEnhance.Contrast(image)
            image = enhancer.enhance(contrast_factor)
        
        # Enhance sharpness
        if sharpness_factor != 1.0:
            enhancer = ImageEnhance.Sharpness(image)
            image = enhancer.enhance(sharpness_factor)
        
        # Enhance brightness
        if brightness_factor != 1.0:
            enhancer = ImageEnhance.Brightness(image)
            image = enhancer.enhance(brightness_factor)
        
        logger.debug(f"Enhanced image: contrast={contrast_factor}, sharpness={sharpness_factor}")
        return image
    except Exception as e:
        logger.warning(f"Image enhancement failed: {e}")
        return image


def convert_to_rgb(image: Image.Image) -> Image.Image:
    """Convert image to RGB mode if necessary"""
    if image.mode == 'RGB':
        return image
    
    if image.mode == 'RGBA':
        # Create white background and paste image
        background = Image.new('RGB', image.size, (255, 255, 255))
        background.paste(image, mask=image.split()[3])  # Use alpha channel as mask
        logger.debug("Converted RGBA to RGB with white background")
        return background
    
    if image.mode in ['P', 'L', 'LA']:
        converted = image.convert('RGB')
        logger.debug(f"Converted {image.mode} to RGB")
        return converted
    
    # For other modes, try direct conversion
    try:
        converted = image.convert('RGB')
        logger.debug(f"Converted {image.mode} to RGB")
        return converted
    except Exception as e:
        logger.error(f"Failed to convert image mode {image.mode} to RGB: {e}")
        return image


def pil_to_cv2(pil_image: Image.Image) -> np.ndarray:
    """Convert PIL Image to OpenCV format (BGR)"""
    # Convert to RGB first if needed
    if pil_image.mode != 'RGB':
        pil_image = convert_to_rgb(pil_image)
    
    # Convert to numpy array
    numpy_image = np.array(pil_image)
    
    # Convert RGB to BGR (OpenCV format)
    cv2_image = cv2.cvtColor(numpy_image, cv2.COLOR_RGB2BGR)
    
    return cv2_image


def cv2_to_pil(cv2_image: np.ndarray) -> Image.Image:
    """Convert OpenCV image (BGR) to PIL Image (RGB)"""
    # Convert BGR to RGB
    rgb_image = cv2.cvtColor(cv2_image, cv2.COLOR_BGR2RGB)
    
    # Convert to PIL Image
    pil_image = Image.fromarray(rgb_image)
    
    return pil_image


def validate_image(image_path: str) -> bool:
    """Validate that image can be opened and is not corrupted"""
    try:
        with Image.open(image_path) as img:
            img.verify()  # Verify image integrity
        
        # Re-open to check it's actually readable
        with Image.open(image_path) as img:
            img.load()  # Force load to catch truncated images
        
        return True
    except Exception as e:
        logger.error(f"Image validation failed for {image_path}: {e}")
        return False