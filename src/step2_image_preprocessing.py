"""
Step 2: Image Preprocessing & Enhancement
Applies CLAHE contrast enhancement and bilateral filtering for noise reduction
"""

import os
import sys
import cv2
import numpy as np
from pathlib import Path
from typing import Optional, Tuple, List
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
    save_image,
    get_image_dimensions
)


@dataclass
class PreprocessingResult:
    """Result from preprocessing a single image"""
    source_file: str
    output_file: Optional[str]
    status: str  # success, failed
    error_message: Optional[str] = None
    original_size: Optional[Tuple[int, int]] = None
    preprocessing_applied: Optional[List[str]] = None


@dataclass
class BatchPreprocessingResult:
    """Result from preprocessing multiple images"""
    total_images: int
    processed_images: int
    failed_images: int
    results: List[PreprocessingResult]
    output_directory: str


class ImagePreprocessor:
    """Preprocesses images using CLAHE and bilateral filtering"""
    
    def __init__(self, config_path: str = "config/config.yaml"):
        """Initialize preprocessor with configuration"""
        self.config = self._load_config(config_path)
        self.setup_logging()
    
    def _load_config(self, config_path: str) -> dict:
        """Load configuration from YAML file"""
        try:
            with open(config_path, 'r') as f:
                config = yaml.safe_load(f)
                return config.get('preprocessing', {})
        except Exception as e:
            logger.warning(f"Could not load config from {config_path}: {e}")
            # Return default config
            return {
                'contrast_enhancement': True,
                'clahe_clip_limit': 2.0,
                'clahe_grid_size': [8, 8],
                'noise_reduction': True,
                'bilateral_d': 9,
                'bilateral_sigma_color': 75,
                'bilateral_sigma_space': 75,
                'sharpening': False,
                'sharpening_strength': 1.0
            }
    
    def setup_logging(self):
        """Configure logging"""
        logger.add(
            "output/logs/step2_preprocessing_{time}.log",
            rotation="10 MB",
            retention="7 days",
            level="DEBUG"
        )
    
    def apply_clahe(self, image: np.ndarray) -> np.ndarray:
        """
        Apply CLAHE (Contrast Limited Adaptive Histogram Equalization)
        
        Why: Enhances local contrast, makes marks more visible
        Works better than global histogram equalization for drawings
        """
        try:
            clip_limit = self.config.get('clahe_clip_limit', 2.0)
            grid_size = tuple(self.config.get('clahe_grid_size', [8, 8]))
            
            # Convert BGR to LAB color space
            # L channel = lightness, A = green-red, B = blue-yellow
            lab = cv2.cvtColor(image, cv2.COLOR_BGR2LAB)
            l, a, b = cv2.split(lab)
            
            # Apply CLAHE only to L channel (lightness)
            clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=grid_size)
            l_enhanced = clahe.apply(l)
            
            # Merge channels back
            enhanced_lab = cv2.merge([l_enhanced, a, b])
            
            # Convert back to BGR
            enhanced = cv2.cvtColor(enhanced_lab, cv2.COLOR_LAB2BGR)
            
            logger.debug(f"Applied CLAHE: clip_limit={clip_limit}, grid_size={grid_size}")
            return enhanced
            
        except Exception as e:
            logger.error(f"CLAHE application failed: {e}")
            return image
    
    def apply_bilateral_filter(self, image: np.ndarray) -> np.ndarray:
        """
        Apply bilateral filter for noise reduction
        
        Why: Reduces noise while preserving edges (unlike Gaussian blur)
        Perfect for engineering drawings with sharp lines and text
        """
        try:
            d = self.config.get('bilateral_d', 9)
            sigma_color = self.config.get('bilateral_sigma_color', 75)
            sigma_space = self.config.get('bilateral_sigma_space', 75)
            
            # Apply bilateral filter
            denoised = cv2.bilateralFilter(
                image,
                d=d,
                sigmaColor=sigma_color,
                sigmaSpace=sigma_space
            )
            
            logger.debug(f"Applied bilateral filter: d={d}, sigmaColor={sigma_color}, sigmaSpace={sigma_space}")
            return denoised
            
        except Exception as e:
            logger.error(f"Bilateral filter failed: {e}")
            return image
    
    def apply_sharpening(self, image: np.ndarray, strength: float = 1.0) -> np.ndarray:
        """
        Apply sharpening filter (optional)
        
        Why: Enhances edges and text clarity
        Use carefully - can amplify noise if too strong
        """
        try:
            # Sharpening kernel
            kernel = np.array([
                [-1, -1, -1],
                [-1,  9, -1],
                [-1, -1, -1]
            ]) * strength / 9.0
            
            # Apply kernel
            sharpened = cv2.filter2D(image, -1, kernel)
            
            logger.debug(f"Applied sharpening: strength={strength}")
            return sharpened
            
        except Exception as e:
            logger.error(f"Sharpening failed: {e}")
            return image
    
    def preprocess_image(self, image_path: str, output_path: Optional[str] = None) -> PreprocessingResult:
        """
        Preprocess a single image
        
        Pipeline:
        1. Load image
        2. Apply CLAHE (contrast enhancement)
        3. Apply bilateral filter (noise reduction)
        4. Optional: Apply sharpening
        5. Save preprocessed image
        """
        logger.info(f"Preprocessing: {image_path}")
        
        # Validate input
        if not validate_file_exists(image_path):
            return PreprocessingResult(
                source_file=image_path,
                output_file=None,
                status="failed",
                error_message="File not found"
            )
        
        try:
            # Load image
            image = load_image(image_path)
            if image is None:
                return PreprocessingResult(
                    source_file=image_path,
                    output_file=None,
                    status="failed",
                    error_message="Failed to load image"
                )
            
            original_size = (image.shape[1], image.shape[0])  # (width, height)
            preprocessing_steps = []
            
            # Step 1: CLAHE contrast enhancement
            if self.config.get('contrast_enhancement', True):
                image = self.apply_clahe(image)
                preprocessing_steps.append('CLAHE')
            
            # Step 2: Bilateral filter (noise reduction)
            if self.config.get('noise_reduction', True):
                image = self.apply_bilateral_filter(image)
                preprocessing_steps.append('Bilateral_Filter')
            
            # Step 3: Optional sharpening
            if self.config.get('sharpening', False):
                strength = self.config.get('sharpening_strength', 1.0)
                image = self.apply_sharpening(image, strength)
                preprocessing_steps.append('Sharpening')
            
            # Generate output path if not provided
            if output_path is None:
                file_info = get_file_info(image_path)
                output_dir = f"output/preprocessed/{file_info['stem']}"
                create_directory(output_dir)
                output_path = f"{output_dir}/{file_info['stem']}_enhanced.png"
            else:
                create_directory(str(Path(output_path).parent))
            
            # Save preprocessed image
            success = save_image(image, output_path)
            
            if success:
                logger.info(f"✅ Preprocessed: {output_path}")
                return PreprocessingResult(
                    source_file=image_path,
                    output_file=output_path,
                    status="success",
                    original_size=original_size,
                    preprocessing_applied=preprocessing_steps
                )
            else:
                return PreprocessingResult(
                    source_file=image_path,
                    output_file=None,
                    status="failed",
                    error_message="Failed to save image"
                )
        
        except Exception as e:
            logger.error(f"Preprocessing failed: {e}")
            return PreprocessingResult(
                source_file=image_path,
                output_file=None,
                status="failed",
                error_message=str(e)
            )
    
    def preprocess_batch(
        self,
        input_dir: str,
        output_dir: Optional[str] = None,
        file_pattern: str = "*.png"
    ) -> BatchPreprocessingResult:
        """
        Preprocess all images in a directory
        
        Args:
            input_dir: Directory containing images from Step 1
            output_dir: Directory to save preprocessed images
            file_pattern: File pattern to match (default: *.png)
        """
        logger.info(f"Batch preprocessing: {input_dir}")
        
        # List all images
        image_files = list(Path(input_dir).glob(file_pattern))
        
        if not image_files:
            logger.warning(f"No images found matching pattern: {file_pattern}")
            return BatchPreprocessingResult(
                total_images=0,
                processed_images=0,
                failed_images=0,
                results=[],
                output_directory=output_dir or ""
            )
        
        logger.info(f"Found {len(image_files)} images to preprocess")
        
        # Setup output directory
        if output_dir is None:
            parent_name = Path(input_dir).name
            output_dir = f"output/preprocessed/{parent_name}"
        create_directory(output_dir)
        
        # Process each image
        results = []
        for image_path in image_files:
            # Generate output path
            output_filename = f"{image_path.stem}_enhanced.png"
            output_path = str(Path(output_dir) / output_filename)
            
            # Preprocess
            result = self.preprocess_image(str(image_path), output_path)
            results.append(result)
        
        # Calculate statistics
        processed = sum(1 for r in results if r.status == "success")
        failed = sum(1 for r in results if r.status == "failed")
        
        logger.info(f"✅ Batch complete: {processed}/{len(image_files)} successful")
        
        return BatchPreprocessingResult(
            total_images=len(image_files),
            processed_images=processed,
            failed_images=failed,
            results=results,
            output_directory=output_dir
        )
    
    def create_comparison_image(
        self,
        original_path: str,
        enhanced_path: str,
        output_path: str
    ) -> bool:
        """
        Create side-by-side comparison image (for testing/validation)
        
        Args:
            original_path: Path to original image
            enhanced_path: Path to enhanced image
            output_path: Path to save comparison
        """
        try:
            original = load_image(original_path)
            enhanced = load_image(enhanced_path)
            
            if original is None or enhanced is None:
                return False
            
            # Ensure same size
            if original.shape != enhanced.shape:
                enhanced = cv2.resize(enhanced, (original.shape[1], original.shape[0]))
            
            # Add labels
            font = cv2.FONT_HERSHEY_SIMPLEX
            cv2.putText(original, "Original", (10, 30), font, 1, (0, 0, 255), 2)
            cv2.putText(enhanced, "Enhanced", (10, 30), font, 1, (0, 255, 0), 2)
            
            # Stack horizontally
            comparison = np.hstack([original, enhanced])
            
            # Save
            success = save_image(comparison, output_path)
            if success:
                logger.info(f"Comparison saved: {output_path}")
            
            return success
            
        except Exception as e:
            logger.error(f"Comparison creation failed: {e}")
            return False


def main():
    """Command-line interface"""
    parser = argparse.ArgumentParser(description="Preprocess images for CAD error detection")
    parser.add_argument("input", help="Input image file or directory")
    parser.add_argument("-o", "--output", help="Output directory")
    parser.add_argument("-c", "--config", default="config/config.yaml", help="Config file")
    parser.add_argument("-v", "--verbose", action="store_true", help="Verbose output")
    parser.add_argument("--compare", action="store_true", help="Create comparison images")
    parser.add_argument("--pattern", default="*.png", help="File pattern for batch mode")
    
    args = parser.parse_args()
    
    # Setup logging
    if args.verbose:
        logger.add(sys.stderr, level="DEBUG")
    else:
        logger.add(sys.stderr, level="INFO")
    
    # Initialize preprocessor
    preprocessor = ImagePreprocessor(args.config)
    
    input_path = Path(args.input)
    
    if input_path.is_file():
        # Single file mode
        result = preprocessor.preprocess_image(str(input_path), args.output)
        
        if result.status == "success":
            print(f"Preprocessing successful")
            print(f"Output: {result.output_file}")
            
            # Create comparison if requested
            if args.compare:
                comparison_path = str(Path(result.output_file).parent / "comparison.png")
                preprocessor.create_comparison_image(
                    str(input_path),
                    result.output_file,
                    comparison_path
                )
                print(f"📊 Comparison: {comparison_path}")
        else:
            print(f"❌ Preprocessing failed: {result.error_message}")
    
    elif input_path.is_dir():
        # Batch mode
        result = preprocessor.preprocess_batch(
            str(input_path),
            args.output,
            args.pattern
        )
        
        print(f"\n Batch preprocessing complete")
        print(f" Processed: {result.processed_images}/{result.total_images}")
        print(f" Output: {result.output_directory}")
        
        # Create comparisons if request
        if args.compare and result.processed_images > 0:
            print("\n📊 Creating comparison images...")
            for res in result.results[:3]:  # First 3 only
                if res.status == "success":
                    comparison_path = str(Path(res.output_file).parent / f"comparison_{Path(res.output_file).stem}.png")
                    preprocessor.create_comparison_image(
                        res.source_file,
                        res.output_file,
                        comparison_path
                    )
    
    else:
        print(f"❌ Invalid input: {args.input}")
        sys.exit(1)


if __name__ == "__main__":
    main()

#python src/step2_image_preprocessing.py  output/images/2D-QC_T100300-U06-LR-001_PS_With-short-Codes -v
 