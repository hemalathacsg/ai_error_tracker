"""
Step 1: PPTX to Image Conversion using LibreOffice + Poppler
Converts PowerPoint slides to high-quality images by rendering the complete slide
"""

import os
import sys
import subprocess
import platform
from pathlib import Path
from typing import List, Optional
from dataclasses import dataclass
from loguru import logger
import yaml
import tempfile
import shutil
from pdf2image import convert_from_path

# Add parent directory to path for imports
sys.path.append(str(Path(__file__).parent.parent))
from src.utils.file_utils import (
    validate_file_exists,
    validate_file_format,
    validate_file_size,
    create_directory,
    get_file_info,
    list_files_in_directory
)
from src.utils.image_utils import (
    resize_image,
    enhance_image,
    load_image_pil,
    save_image_pil
)


@dataclass
class SlideConversionResult:
    """Result from converting a single slide"""
    slide_number: int
    output_path: Optional[str]
    conversion_status: str  # success, failed
    error_message: Optional[str] = None
    original_size: Optional[tuple] = None
    final_size: Optional[tuple] = None


@dataclass
class PPTXConversionResult:
    """Result from converting entire PPTX file"""
    source_file: str
    total_slides: int
    converted_slides: int
    failed_slides: int
    slides: List[SlideConversionResult]
    output_directory: str


class PPTXToImageConverter:
    """Converts PPTX slides to images using LibreOffice + Poppler"""
    
    def __init__(self, config_path: str = "config/config.yaml"):
        """Initialize converter with configuration"""
        self.config = self._load_config(config_path)
        self.setup_logging()
        self.libreoffice_path = self._find_libreoffice()
    
    def _load_config(self, config_path: str) -> dict:
        """Load configuration from YAML file"""
        try:
            with open(config_path, 'r') as f:
                return yaml.safe_load(f)
        except Exception as e:
            logger.warning(f"Could not load config from {config_path}: {e}")
            return {
                'input': {
                    'supported_formats': ['pptx', 'ppt'],
                    'max_file_size_mb': 100,
                    'max_slides': 200
                },
                'image_conversion': {
                    'dpi': 300,
                    'output_format': 'png',
                    'max_dimension': 4000,
                    'min_dimension': 800,
                    'enhance_contrast': False,
                    'enhance_sharpness': False,
                    'contrast_factor': 1.2,
                    'sharpness_factor': 1.3
                }
            }
    
    def setup_logging(self):
        """Configure logging"""
        logger.add(
            "output/logs/step1_conversion_{time}.log",
            rotation="10 MB",
            retention="7 days",
            level="DEBUG"
        )
    
    def _find_libreoffice(self) -> Optional[str]:
        """Find LibreOffice executable"""
        system = platform.system()
        
        possible_paths = []
        if system == "Windows":
            possible_paths = [
                r"C:\Program Files\LibreOffice\program\soffice.exe",
                r"C:\Program Files (x86)\LibreOffice\program\soffice.exe",
            ]
        elif system == "Darwin":  # macOS
            possible_paths = [
                "/Applications/LibreOffice.app/Contents/MacOS/soffice",
            ]
        else:  # Linux
            possible_paths = [
                "/usr/bin/soffice",
                "/usr/bin/libreoffice",
            ]
        
        # Check each path
        for path in possible_paths:
            if os.path.exists(path):
                logger.info(f"Found LibreOffice at: {path}")
                return path
        
        # Try to find in PATH
        try:
            result = subprocess.run(
                ["soffice", "--version"],
                capture_output=True,
                text=True,
                timeout=5
            )
            if result.returncode == 0:
                logger.info("Found LibreOffice in PATH")
                return "soffice"
        except:
            pass
        
        logger.error("LibreOffice not found! Please install LibreOffice.")
        return None
    
    def validate_dependencies(self) -> bool:
        """Check if LibreOffice is available (pdf2image handles Poppler)"""
        if not self.libreoffice_path:
            logger.error("LibreOffice not found")
            return False
        logger.info("LibreOffice found")
        logger.info("pdf2image will handle Poppler internally")
        return True
    
    def validate_input(self, file_path: str) -> bool:
        """Validate input PPTX file"""
        if not validate_file_exists(file_path):
            return False
        if not validate_file_format(file_path, self.config['input']['supported_formats']):
            return False
        if not validate_file_size(file_path, self.config['input']['max_file_size_mb']):
            return False
        return True
    
    def convert_pptx_to_pdf(self, pptx_path: str, output_pdf: str) -> bool:
        """Convert PPTX to PDF using LibreOffice"""
        try:
            temp_dir = Path(output_pdf).parent
            
            # LibreOffice command
            cmd = [
                self.libreoffice_path,
                "--headless",
                "--convert-to", "pdf",
                "--outdir", str(temp_dir),
                pptx_path
            ]
            
            logger.debug(f"Running LibreOffice: {' '.join(cmd)}")
            
            result = subprocess.run(
                cmd,
                capture_output=True,
                text=True,
                timeout=300  # 5 minutes max
            )
            
            if result.returncode != 0:
                logger.error(f"LibreOffice failed: {result.stderr}")
                return False
            
            # LibreOffice creates PDF with same name as input
            expected_pdf = temp_dir / f"{Path(pptx_path).stem}.pdf"
            
            if not expected_pdf.exists():
                logger.error(f"PDF not created: {expected_pdf}")
                return False
            
            # Rename to expected output
            if str(expected_pdf) != output_pdf:
                shutil.move(str(expected_pdf), output_pdf)
            
            logger.info(f"PDF created: {output_pdf}")
            return True
            
        except subprocess.TimeoutExpired:
            logger.error("LibreOffice conversion timed out")
            return False
        except Exception as e:
            logger.error(f"LibreOffice conversion failed: {e}")
            return False
    
    def convert_pdf_to_images(self, pdf_path: str, output_dir: str) -> List[str]:
        """Convert PDF pages to images using pdf2image (Poppler wrapper)"""
        try:
            dpi = self.config['image_conversion'].get('dpi', 300)
            output_format = self.config['image_conversion'].get('output_format', 'png')
            
            logger.debug(f"Converting PDF to images at {dpi} DPI")
            
            # Convert PDF to PIL Images using pdf2image
            pil_images = convert_from_path(
                pdf_path,
                dpi=dpi,
                fmt=output_format
            )
            
            # Save each page as image
            image_files = []
            for idx, pil_image in enumerate(pil_images, start=1):
                output_filename = f"slide-{idx}.{output_format}"
                output_path = Path(output_dir) / output_filename
                
                # Save image
                pil_image.save(str(output_path), output_format.upper())
                image_files.append(str(output_path))
            
            logger.info(f"Generated {len(image_files)} images")
            return image_files
            
        except Exception as e:
            logger.error(f"PDF to image conversion failed: {e}")
            return []
    
    def process_image(self, image_path: str, output_path: str) -> Optional[tuple]:
        """Process and enhance converted image"""
        try:
            config = self.config['image_conversion']
            
            # Load image
            image = load_image_pil(image_path)
            if not image:
                return None
            
            original_size = image.size
            
            # Resize if needed
            image = resize_image(
                image,
                max_dimension=config['max_dimension'],
                min_dimension=config['min_dimension']
            )
            
            # Enhance image (only if enabled in config)
            if config.get('enhance_contrast', False) or config.get('enhance_sharpness', False):
                try:
                    image = enhance_image(
                        image,
                        contrast_factor=config.get('contrast_factor', 1.0) if config.get('enhance_contrast', False) else 1.0,
                        sharpness_factor=config.get('sharpness_factor', 1.0) if config.get('enhance_sharpness', False) else 1.0
                    )
                except Exception as e:
                    logger.warning(f"Enhancement failed, skipping: {e}")
            
            final_size = image.size
            
            # Save processed image
            success = save_image_pil(image, output_path)
            
            if success:
                return (original_size, final_size)
            return None
            
        except Exception as e:
            logger.error(f"Image processing failed: {e}")
            return None
    
    def convert(self, pptx_path: str, output_dir: Optional[str] = None) -> PPTXConversionResult:
        """Convert all slides in PPTX to images"""
        logger.info(f"Starting conversion: {pptx_path}")
        
        # Validate dependencies
        if not self.validate_dependencies():
            raise RuntimeError("Missing dependencies: LibreOffice or Poppler")
        
        # Validate input
        if not self.validate_input(pptx_path):
            raise ValueError(f"Invalid input file: {pptx_path}")
        
        # Setup output directory
        if output_dir is None:
            file_info = get_file_info(pptx_path)
            output_dir = f"output/images/{file_info['stem']}"
        
        create_directory(output_dir, clean_existing=False)
        logger.info(f"Output directory: {output_dir}")
        
        # Create temp directory for intermediate files
        with tempfile.TemporaryDirectory() as temp_dir:
            temp_dir = Path(temp_dir)
            
            # Step 1: PPTX → PDF
            pdf_path = temp_dir / "presentation.pdf"
            logger.info("Step 1/3: Converting PPTX to PDF...")
            if not self.convert_pptx_to_pdf(pptx_path, str(pdf_path)):
                raise RuntimeError("Failed to convert PPTX to PDF")
            
            # Step 2: PDF → Images
            logger.info("Step 2/3: Converting PDF to images...")
            raw_images = self.convert_pdf_to_images(str(pdf_path), str(temp_dir))
            if not raw_images:
                raise RuntimeError("Failed to convert PDF to images")
            
            # Step 3: Process and save images
            logger.info("Step 3/3: Processing and enhancing images...")
            slide_results = []
            
            for idx, raw_image_path in enumerate(raw_images, start=1):
                output_filename = f"slide_{idx:03d}.{self.config['image_conversion']['output_format']}"
                output_path = str(Path(output_dir) / output_filename)
                
                sizes = self.process_image(raw_image_path, output_path)
                
                if sizes:
                    original_size, final_size = sizes
                    logger.info(f"Slide {idx}: Success - {output_path}")
                    slide_results.append(SlideConversionResult(
                        slide_number=idx,
                        output_path=output_path,
                        conversion_status="success",
                        original_size=original_size,
                        final_size=final_size
                    ))
                else:
                    logger.error(f"Slide {idx}: Processing failed")
                    slide_results.append(SlideConversionResult(
                        slide_number=idx,
                        output_path=None,
                        conversion_status="failed",
                        error_message="Image processing failed"
                    ))
        
        # Calculate statistics
        converted = sum(1 for r in slide_results if r.conversion_status == "success")
        failed = sum(1 for r in slide_results if r.conversion_status == "failed")
        total = len(slide_results)
        
        logger.info(f"Conversion complete: {converted}/{total} slides successful")
        
        return PPTXConversionResult(
            source_file=pptx_path,
            total_slides=total,
            converted_slides=converted,
            failed_slides=failed,
            slides=slide_results,
            output_directory=output_dir
        )


def main():
    """Command-line interface"""
    import argparse
    
    parser = argparse.ArgumentParser(description="Convert PPTX slides to images")
    parser.add_argument("input", help="Input PPTX file or directory")
    parser.add_argument("-o", "--output", help="Output directory")
    parser.add_argument("-c", "--config", default="config/config.yaml", help="Config file path")
    parser.add_argument("-v", "--verbose", action="store_true", help="Verbose output")
    
    args = parser.parse_args()
    
    # Setup logging
    if args.verbose:
        logger.add(sys.stderr, level="DEBUG")
    else:
        logger.add(sys.stderr, level="INFO")
    
    # Initialize converter
    converter = PPTXToImageConverter(args.config)
    
    # Process input
    input_path = Path(args.input)
    
    if input_path.is_file():
        # Single file
        result = converter.convert(str(input_path), args.output)
        print(f"\nConverted {result.converted_slides}/{result.total_slides} slides")
        print(f"Output: {result.output_directory}")
    
    elif input_path.is_dir():
        # Directory - process all PPTX files
        pptx_files = list_files_in_directory(str(input_path), ['pptx', 'ppt'])
        print(f"Found {len(pptx_files)} PPTX files")
        
        for pptx_file in pptx_files:
            print(f"\nProcessing: {Path(pptx_file).name}")
            try:
                result = converter.convert(pptx_file, args.output)
                print(f"   Success: {result.converted_slides}/{result.total_slides} slides")
            except Exception as e:
                print(f"   Failed: {e}")
    
    else:
        print(f"Invalid input: {args.input}")
        sys.exit(1)


if __name__ == "__main__":
    main()


#python src/step1_pptx_to_image.py "input/pptx_files/2D-QC_T100300-U06-LR-001_PS_With-short-Codes.pptx" -v
