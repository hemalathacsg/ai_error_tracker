"""
File Utilities for CAD Error Extraction
Handles file validation, path management, and directory operations
"""

import os
import shutil
from pathlib import Path
from typing import List, Optional, Tuple
from datetime import datetime
from loguru import logger


def validate_file_exists(file_path: str) -> bool:
    """Check if file exists and is accessible"""
    path = Path(file_path)
    if not path.exists():
        logger.error(f"File not found: {file_path}")
        return False
    if not path.is_file():
        logger.error(f"Path is not a file: {file_path}")
        return False
    return True


def validate_file_format(file_path: str, supported_formats: List[str]) -> bool:
    """Check if file format is supported"""
    extension = Path(file_path).suffix.lower().lstrip('.')
    if extension not in supported_formats:
        logger.error(f"Unsupported format: {extension}. Supported: {supported_formats}")
        return False
    return True


def validate_file_size(file_path: str, max_size_mb: int) -> bool:
    """Check if file size is within limits"""
    size_mb = os.path.getsize(file_path) / (1024 * 1024)
    if size_mb > max_size_mb:
        logger.error(f"File too large: {size_mb:.2f}MB. Max allowed: {max_size_mb}MB")
        return False
    return True


def get_file_info(file_path: str) -> dict:
    """Get file information"""
    path = Path(file_path)
    return {
        "name": path.name,
        "stem": path.stem,  # filename without extension
        "extension": path.suffix.lower().lstrip('.'),
        "size_bytes": os.path.getsize(file_path),
        "size_mb": os.path.getsize(file_path) / (1024 * 1024),
        "full_path": str(path.absolute()),
        "parent_dir": str(path.parent),
        "modified_time": datetime.fromtimestamp(os.path.getmtime(file_path))
    }


def create_directory(dir_path: str, clean_existing: bool = False) -> bool:
    """Create directory if it doesn't exist"""
    try:
        path = Path(dir_path)
        if path.exists() and clean_existing:
            shutil.rmtree(path)
            logger.info(f"Cleaned existing directory: {dir_path}")
        path.mkdir(parents=True, exist_ok=True)
        logger.debug(f"Directory ready: {dir_path}")
        return True
    except Exception as e:
        logger.error(f"Failed to create directory {dir_path}: {e}")
        return False


def list_files_in_directory(dir_path: str, extensions: Optional[List[str]] = None) -> List[str]:
    """List all files in directory with optional extension filter"""
    path = Path(dir_path)
    if not path.exists():
        logger.warning(f"Directory does not exist: {dir_path}")
        return []
    
    files = []
    for file_path in path.iterdir():
        if file_path.is_file():
            if extensions is None:
                files.append(str(file_path))
            elif file_path.suffix.lower().lstrip('.') in extensions:
                files.append(str(file_path))
    
    return sorted(files)


def generate_output_filename(
    source_file: str,
    slide_number: int,
    output_dir: str,
    output_format: str = "png"
) -> str:
    """Generate standardized output filename for converted images"""
    source_stem = Path(source_file).stem
    # Clean filename - remove special characters
    clean_stem = "".join(c if c.isalnum() or c in "-_" else "_" for c in source_stem)
    filename = f"{clean_stem}_slide_{slide_number:03d}.{output_format}"
    return str(Path(output_dir) / filename)


def cleanup_temp_files(dir_path: str, older_than_hours: int = 24) -> int:
    """Remove temporary files older than specified hours"""
    count = 0
    path = Path(dir_path)
    if not path.exists():
        return 0
    
    cutoff_time = datetime.now().timestamp() - (older_than_hours * 3600)
    
    for file_path in path.rglob("*"):
        if file_path.is_file():
            if os.path.getmtime(file_path) < cutoff_time:
                try:
                    os.remove(file_path)
                    count += 1
                except Exception as e:
                    logger.warning(f"Could not remove {file_path}: {e}")
    
    logger.info(f"Cleaned up {count} temporary files")
    return count


def get_unique_filename(file_path: str) -> str:
    """If file exists, append timestamp to make unique"""
    path = Path(file_path)
    if not path.exists():
        return file_path
    
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    new_name = f"{path.stem}_{timestamp}{path.suffix}"
    return str(path.parent / new_name)