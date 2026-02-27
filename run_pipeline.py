"""
Master Pipeline Script - AI-Powered Engineering Drawing Error Detection
Runs complete pipeline from PPTX to Excel report

Usage:
    Single file:  python run_pipeline.py input.pptx
    Batch mode:   python run_pipeline.py --batch input_folder/ -o output_folder/
    With config:  python run_pipeline.py input.pptx -c config/config.yaml
"""

import sys
import os
import argparse
import subprocess
from pathlib import Path
from datetime import datetime
from loguru import logger
import json


class ErrorDetectionPipeline:
    """Complete error detection pipeline orchestrator"""
    
    def __init__(self, config_path: str = "config/config.yaml"):
        """
        Initialize pipeline
        
        Args:
            config_path: Path to configuration file
        """
        self.config_path = config_path
        # Get absolute path of this script's directory
        self.project_root = Path(__file__).parent.absolute()
        self.src_dir = self.project_root / "src"
        
        # Verify all scripts exist
        self.scripts = {
            'step1': self.src_dir / 'step1_pptx_to_image.py',
            'step2': self.src_dir / 'step2_image_preprocessing.py',
            'step3': self.src_dir / 'step3_red_detection.py',
            'step4': self.src_dir / 'step4_red_contour_detection.py',
            'step5': self.src_dir / 'step5_routing.py',
            'step5b': self.src_dir / 'step5b_smart_cropping.py',
            'step6': self.src_dir / 'step6_vlm_classification.py',
            'step7': self.src_dir / 'step7_excel_report.py'
        }
        
        self._verify_scripts()
    
    def _verify_scripts(self):
        """Verify all required scripts exist"""
        missing = []
        for name, path in self.scripts.items():
            if not path.exists():
                missing.append(str(path))
        
        if missing:
            logger.error(f"Missing scripts: {missing}")
            raise FileNotFoundError(f"Required scripts not found: {missing}")
        
        logger.debug("✅ All pipeline scripts verified")
    
    def _run_command(self, cmd: list, step_name: str):
        """
        Run command and handle errors
        
        Args:
            cmd: Command list
            step_name: Step name for logging
        """
        logger.info(f"▶️  Running {step_name}...")
        
        try:
            # Set UTF-8 encoding for subprocess on Windows
            env = os.environ.copy()
            if sys.platform == 'win32':
                env['PYTHONIOENCODING'] = 'utf-8'
            
            result = subprocess.run(
                cmd,
                capture_output=True,
                text=True,
                check=True,
                cwd=str(self.project_root),
                env=env,  # Pass environment with UTF-8 encoding
                encoding='utf-8',  # Explicitly set encoding
                errors='replace'  # Replace problematic chars instead of crashing
            )
            
            # Log output if verbose
            if result.stdout:
                logger.debug(result.stdout)
            
            logger.info(f"✅ {step_name} completed")
            return result
            
        except subprocess.CalledProcessError as e:
            logger.error(f"❌ {step_name} failed!")
            logger.error(f"Error: {e.stderr}")
            raise
    
    def process_single_file(
        self,
        pptx_path: str,
        output_base: str = "output",
        verbose: bool = False,
        vlm_model: str = "models/GLM-4.6V-Flash-Q6_K.gguf"
    ) -> dict:
        """
        Process single PPTX file through complete pipeline
        
        Args:
            pptx_path: Path to input PPTX file
            output_base: Base output directory
            verbose: Enable verbose logging
            vlm_model: Path to VLM model
        
        Returns:
            Dictionary with output paths
        """
        
        pptx_path = Path(pptx_path).absolute()
        output_base = Path(output_base).absolute()
        
        if not pptx_path.exists():
            raise FileNotFoundError(f"PPTX file not found: {pptx_path}")
        
        # Project name from filename
        project_name = pptx_path.stem
        
        logger.info(f"{'='*60}")
        logger.info(f"🚀 Processing: {pptx_path.name}")
        logger.info(f"📁 Project: {project_name}")
        logger.info(f"{'='*60}")
        
        start_time = datetime.now()
        
        # Define output directories
        images_dir = output_base / "images" / project_name
        preprocessed_dir = output_base / "preprocessed" / project_name
        detections_dir = output_base / "detections" / project_name
        routing_dir = output_base / "routing" / project_name
        crops_dir = output_base / "crops" / "routing"
        
        verbose_flag = ["-v"] if verbose else []
        
        try:
            # Step 1: PPTX to Images
            logger.info("📄 Step 1/7: Converting PPTX to images...")
            self._run_command([
                "python", str(self.scripts['step1']),
                str(pptx_path),
                "-o", str(images_dir)
            ] + verbose_flag, "Step 1 - PPTX to Images")
            
            # Step 2: Preprocessing
            logger.info("🔧 Step 2/7: Preprocessing images...")
            self._run_command([
                "python", str(self.scripts['step2']),
                str(images_dir),
                "-o", str(preprocessed_dir),
                "-c", str(self.config_path)
            ] + verbose_flag, "Step 2 - Preprocessing")
            
            # Step 3: Color Detection
            logger.info("🔴 Step 3/7: Detecting red marks...")
            self._run_command([
                "python", str(self.scripts['step3']),
                str(preprocessed_dir),
                "-o", str(detections_dir),
                "-c", str(self.config_path)
            ] + verbose_flag, "Step 3 - Color Detection")
            
            # Step 4: Contour Detection
            logger.info("📐 Step 4/7: Refining contours...")
            # Step 4 needs the DIRECTORY with masks, not the JSON file
            self._run_command([
                "python", str(self.scripts['step4']),
                str(detections_dir),  # Pass directory, not JSON file
                str(preprocessed_dir),
                "-c", str(self.config_path)
            ] + verbose_flag, "Step 4 - Contour Detection")
            
            # Step 5A: Routing
            logger.info("🎯 Step 5A/7: Intelligent routing...")
            # After Step 4, red_detections.json is in detections_dir
            red_detections = detections_dir / "red_detections.json"
            self._run_command([
                "python", str(self.scripts['step5']),
                str(red_detections),
                str(preprocessed_dir),
                "-o", str(routing_dir),
                "-c", str(self.config_path)
            ] + verbose_flag, "Step 5A - Routing")
            
            # Step 5B: Smart Cropping
            logger.info("✂️  Step 5B/7: Smart cropping...")
            vlm_queue = routing_dir / "vlm_queue.json"
            self._run_command([
                "python", str(self.scripts['step5b']),
                str(vlm_queue),
                str(preprocessed_dir),
                "-o", str(crops_dir),
                "-c", str(self.config_path)
            ] + verbose_flag, "Step 5B - Smart Cropping")
            
            # Step 6: VLM Classification
            logger.info("🤖 Step 6/7: VLM classification...")
            first_slide = preprocessed_dir / "slide_001_enhanced.png"
            if not first_slide.exists():
                first_slide = preprocessed_dir / "comparison_slide_001.png"
            
            cmd_step6 = [
                "python", str(self.scripts['step6']),
                str(vlm_queue),
                str(crops_dir),
                "-m", str(vlm_model)
            ]
            
            if first_slide.exists():
                cmd_step6.extend(["--first-slide", str(first_slide)])
            
            cmd_step6.extend(verbose_flag)
            
            self._run_command(cmd_step6, "Step 6 - VLM Classification")
            
            # Step 7: Excel Report
            logger.info("📊 Step 7/7: Generating Excel report...")
            vlm_results = routing_dir / "vlm_results.json"
            excel_output = routing_dir / "errors_report.xlsx"
            
            self._run_command([
                "python", str(self.scripts['step7']),
                str(vlm_results),
                "-o", str(excel_output)
            ] + verbose_flag, "Step 7 - Excel Report")
            
            # Calculate elapsed time
            elapsed = (datetime.now() - start_time).total_seconds()
            
            # Load results for summary
            with open(vlm_results, 'r') as f:
                results_data = json.load(f)
            
            # Success summary
            logger.info(f"\n{'='*60}")
            logger.info(f"✅ Pipeline completed successfully!")
            logger.info(f"{'='*60}")
            logger.info(f"⏱️  Total time: {elapsed:.1f}s ({elapsed/60:.1f} min)")
            logger.info(f"📊 Errors detected: {len(results_data.get('results', []))}")
            logger.info(f"📁 Excel report: {excel_output}")
            logger.info(f"{'='*60}")
            
            return {
                'success': True,
                'project_name': project_name,
                'excel_report': str(excel_output),
                'vlm_results': str(vlm_results),
                'total_errors': len(results_data.get('results', [])),
                'elapsed_seconds': elapsed,
                'output_dirs': {
                    'images': str(images_dir),
                    'preprocessed': str(preprocessed_dir),
                    'detections': str(detections_dir),
                    'routing': str(routing_dir),
                    'crops': str(crops_dir)
                }
            }
            
        except Exception as e:
            logger.error(f"\n{'='*60}")
            logger.error(f"❌ Pipeline failed: {e}")
            logger.error(f"{'='*60}")
            raise
    
    def process_batch(
        self,
        input_folder: str,
        output_base: str = "output",
        verbose: bool = False,
        vlm_model: str = "models/GLM-4.6V-Flash-Q6_K.gguf"
    ) -> dict:
        """
        Process multiple PPTX files in batch
        
        Args:
            input_folder: Folder containing PPTX files
            output_base: Base output directory
            verbose: Enable verbose logging
            vlm_model: Path to VLM model
        
        Returns:
            Dictionary with batch results
        """
        
        input_folder = Path(input_folder).absolute()
        
        if not input_folder.exists():
            raise FileNotFoundError(f"Input folder not found: {input_folder}")
        
        # Find all PPTX files
        pptx_files = list(input_folder.glob("*.pptx")) + list(input_folder.glob("*.PPTX"))
        
        if not pptx_files:
            logger.warning(f"No PPTX files found in {input_folder}")
            return {'success': False, 'message': 'No PPTX files found'}
        
        logger.info(f"{'='*60}")
        logger.info(f"📦 Batch Processing Mode")
        logger.info(f"📁 Input folder: {input_folder}")
        logger.info(f"📊 Files found: {len(pptx_files)}")
        logger.info(f"{'='*60}\n")
        
        start_time = datetime.now()
        
        results = {
            'total_files': len(pptx_files),
            'successful': 0,
            'failed': 0,
            'files': []
        }
        
        for idx, pptx_file in enumerate(pptx_files, 1):
            logger.info(f"\n{'─'*60}")
            logger.info(f"Processing [{idx}/{len(pptx_files)}]: {pptx_file.name}")
            logger.info(f"{'─'*60}")
            
            try:
                file_result = self.process_single_file(
                    pptx_path=str(pptx_file),
                    output_base=output_base,
                    verbose=verbose,
                    vlm_model=vlm_model
                )
                
                results['successful'] += 1
                results['files'].append({
                    'filename': pptx_file.name,
                    'status': 'success',
                    'excel_report': file_result['excel_report'],
                    'total_errors': file_result['total_errors'],
                    'elapsed_seconds': file_result['elapsed_seconds']
                })
                
            except Exception as e:
                logger.error(f"Failed to process {pptx_file.name}: {e}")
                results['failed'] += 1
                results['files'].append({
                    'filename': pptx_file.name,
                    'status': 'failed',
                    'error': str(e)
                })
        
        # Batch summary
        elapsed = (datetime.now() - start_time).total_seconds()
        
        logger.info(f"\n{'='*60}")
        logger.info(f"📦 Batch Processing Complete!")
        logger.info(f"{'='*60}")
        logger.info(f"⏱️  Total time: {elapsed:.1f}s ({elapsed/60:.1f} min)")
        logger.info(f"✅ Successful: {results['successful']}/{results['total_files']}")
        logger.info(f"❌ Failed: {results['failed']}/{results['total_files']}")
        logger.info(f"📁 Output: {output_base}")
        logger.info(f"{'='*60}")
        
        # Save batch summary
        summary_file = Path(output_base) / f"batch_summary_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json"
        summary_file.parent.mkdir(parents=True, exist_ok=True)
        
        with open(summary_file, 'w') as f:
            json.dump(results, f, indent=2)
        
        logger.info(f"📋 Batch summary saved: {summary_file}")
        
        return results


def main():
    """Command-line interface"""
    
    parser = argparse.ArgumentParser(
        description="AI-Powered Engineering Drawing Error Detection Pipeline",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  Single file:
    python run_pipeline.py drawing.pptx
    
  Single file with custom output:
    python run_pipeline.py drawing.pptx -o my_output/
    
  Batch processing:
    python run_pipeline.py --batch drawings_folder/ -o results/
    
  With custom VLM model:
    python run_pipeline.py drawing.pptx -m models/my_model.gguf
    
  Verbose mode:
    python run_pipeline.py drawing.pptx -v
        """
    )
    
    parser.add_argument(
        "input",
        help="Input PPTX file or folder (with --batch)"
    )
    
    parser.add_argument(
        "-b", "--batch",
        action="store_true",
        help="Batch processing mode (process all PPTX files in folder)"
    )
    
    parser.add_argument(
        "-o", "--output",
        default="output",
        help="Output directory (default: output/)"
    )
    
    parser.add_argument(
        "-c", "--config",
        default="config/config.yaml",
        help="Configuration file (default: config/config.yaml)"
    )
    
    parser.add_argument(
        "-m", "--model",
        default="models/GLM-4.6V-Flash-Q6_K.gguf",
        help="VLM model path (default: models/GLM-4.6V-Flash-Q6_K.gguf)"
    )
    
    parser.add_argument(
        "-v", "--verbose",
        action="store_true",
        help="Enable verbose logging"
    )
    
    args = parser.parse_args()
    
    # Setup logging
    logger.remove()
    log_level = "DEBUG" if args.verbose else "INFO"
    logger.add(
        sys.stderr,
        level=log_level,
        format="<green>{time:HH:mm:ss}</green> | <level>{level: <8}</level> | <level>{message}</level>"
    )
    
    # Add file logging
    log_file = Path(args.output) / "pipeline.log"
    log_file.parent.mkdir(parents=True, exist_ok=True)
    logger.add(
        log_file,
        level="DEBUG",
        format="{time:YYYY-MM-DD HH:mm:ss} | {level: <8} | {message}"
    )
    
    try:
        # Initialize pipeline
        pipeline = ErrorDetectionPipeline(config_path=args.config)
        
        # Run pipeline
        if args.batch:
            # Batch mode
            results = pipeline.process_batch(
                input_folder=args.input,
                output_base=args.output,
                verbose=args.verbose,
                vlm_model=args.model
            )
            
            # Exit with error code if any failed
            if results['failed'] > 0:
                sys.exit(1)
        
        else:
            # Single file mode
            result = pipeline.process_single_file(
                pptx_path=args.input,
                output_base=args.output,
                verbose=args.verbose,
                vlm_model=args.model
            )
            
            print(f"\n✅ Success! Excel report: {result['excel_report']}")
    
    except KeyboardInterrupt:
        logger.warning("\n⚠️  Pipeline interrupted by user")
        sys.exit(1)
    
    except Exception as e:
        logger.error(f"\n❌ Pipeline failed: {e}")
        if args.verbose:
            import traceback
            traceback.print_exc()
        sys.exit(1)


if __name__ == "__main__":
    main()

#python run_pipeline.py "input\pptx_files\2D-QC_T100309-U06-LR-001_SM_With-short-Codes.pptx" -v