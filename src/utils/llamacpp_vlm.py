"""
Ollama VLM wrapper for GLM-4.6V
Much faster and more reliable than llama.cpp for vision models
"""

import json
import subprocess
from pathlib import Path
from typing import Dict
from loguru import logger


ERROR_CLASSIFICATION_PROMPT = """You are analyzing an engineering drawing error mark.

The image shows a red mark on a technical drawing indicating an error.

ERROR CATEGORIES (choose one):
- Title block
- Dittos
- Views
- Reference Wrong
- Dimensions Missing
- Dimensions Wrong
- Tolerances
- Hole Callout
- Surface Finish
- Material
- Heat treatment Note
- Flame Cut Sheet
- BOM (Bill of Materials)
- Others
- Sheets

Analyze the error and provide:
1. error_category: Which category from the list above
2. description: Clear description of what's wrong (20-50 words)
3. severity: Critical, Major, or Minor
4. location: Where on the drawing (e.g., "BOM table, Name column")
5. affected_items: List of items affected (if applicable)

Return ONLY valid JSON:
{
    "error_category": "...",
    "description": "...",
    "severity": "...",
    "location": "...",
    "affected_items": [...]
}

No markdown, no explanation, only JSON."""


METADATA_EXTRACTION_PROMPT = """You are analyzing a technical drawing title block.

Extract the following information from this image:

REQUIRED FIELDS:
- project_name: Full project identifier
- tool_no: Tool number
- unit_no: Unit number
- employee_name: Quality checker name
- employee_id: Employee ID
- date_checked: Date in DD-MMM-YY format
- quality_source: Company/source name

Look for tables, title blocks, and header information.

Return ONLY valid JSON:
{
    "project_name": "...",
    "tool_no": "...",
    "unit_no": "...",
    "employee_name": "...",
    "employee_id": "...",
    "date_checked": "...",
    "quality_source": "..."
}

If any field is not found, use "Not Found".
No markdown, no explanation, only JSON."""


class OllamaVLM:
    """VLM using Ollama (optimized for vision)"""
    
    def __init__(
        self,
        model_name: str = "haervwe/GLM-4.6V-Flash-9B",
        **kwargs  # Accept and ignore llama.cpp args for compatibility
    ):
        """Initialize Ollama VLM"""
        
        self.model_name = model_name
        
        # Check if Ollama is installed
        try:
            result = subprocess.run(
                ["ollama", "list"],
                capture_output=True,
                text=True,
                timeout=15
            )
            
            if result.returncode != 0:
                raise RuntimeError("Ollama not installed or not in PATH")
            
            # Check if model is available
            if self.model_name not in result.stdout:
                logger.warning(f"Model {self.model_name} not found locally")
                logger.info(f"Run: ollama pull {self.model_name}")
                raise RuntimeError(f"Model not found. Run: ollama pull {self.model_name}")
            
        except FileNotFoundError:
            raise RuntimeError(
                "Ollama not installed!\n"
                "Download from: https://ollama.com/download\n"
                "Or run: winget install Ollama.Ollama"
            )
        
        logger.info(f"✅ Ollama VLM initialized")
        logger.info(f"   Model: {self.model_name}")
    
    def query(
        self,
        image_path: str,
        prompt: str,
        **kwargs  # Accept and ignore extra args
    ) -> str:
        """Query VLM with image and prompt"""
        
        image_path = Path(image_path).absolute()
        logger.debug(f"Querying VLM: {image_path.name}")
        
        # Build Ollama command
        cmd = [
            "ollama",
            "run",
            self.model_name,
            prompt,
            str(image_path)
        ]
        
        try:
            logger.debug("Running Ollama inference...")
            
            result = subprocess.run(
                cmd,
                capture_output=True,
                text=True,
                encoding='utf-8',
                errors='replace',
                timeout=600  # 2 minutes max per image
            )
            
            if result.returncode != 0:
                logger.error(f"Ollama error: {result.stderr}")
                return ""
            
            response = result.stdout.strip()
            logger.debug(f"Response length: {len(response)} chars")
            
            return response
            
        except subprocess.TimeoutExpired:
            logger.error("Ollama query timeout (120s)")
            return ""
        except Exception as e:
            logger.error(f"Ollama query failed: {e}")
            return ""
    
    def classify_error(self, image_path: str) -> Dict:
        """Classify error from crop image"""
        
        response = self.query(image_path, ERROR_CLASSIFICATION_PROMPT)
        
        try:
            # Try to find JSON block
            start = response.find('{')
            end = response.rfind('}') + 1
            
            if start >= 0 and end > start:
                json_str = response[start:end]
                result = json.loads(json_str)
                
                # Validate required fields
                required_fields = ['error_category', 'description', 'severity']
                if all(field in result for field in required_fields):
                    # Ensure optional fields have defaults
                    if 'location' not in result:
                        result['location'] = "Not specified"
                    if 'affected_items' not in result:
                        result['affected_items'] = []
                    elif not isinstance(result['affected_items'], list):
                        result['affected_items'] = []
                    
                    logger.debug(f"✅ Parsed: {result['error_category']}")
                    return result
                    
        except json.JSONDecodeError as e:
            logger.warning(f"JSON parse error: {e}")
            logger.debug(f"Response was: {response[:200]}")
        except Exception as e:
            logger.error(f"Unexpected error: {e}")
        
        # Fallback
        return {
            "error_category": "Others",
            "description": "Unable to classify error",
            "severity": "Minor",
            "location": "Unknown",
            "affected_items": []
        }
    
    def extract_metadata(self, first_slide_path: str) -> Dict:
        """Extract metadata from first slide"""
        
        response = self.query(first_slide_path, METADATA_EXTRACTION_PROMPT)
        
        try:
            start = response.find('{')
            end = response.rfind('}') + 1
            
            if start >= 0 and end > start:
                json_str = response[start:end]
                metadata = json.loads(json_str)
                
                expected_fields = ['project_name', 'tool_no', 'unit_no', 'employee_name', 
                                  'employee_id', 'date_checked', 'quality_source']
                
                if isinstance(metadata, dict):
                    for field in expected_fields:
                        if field not in metadata:
                            metadata[field] = "Not Found"
                    
                    logger.debug(f"✅ Metadata extracted")
                    return metadata
                    
        except json.JSONDecodeError as e:
            logger.warning(f"Metadata JSON parse error: {e}")
        except Exception as e:
            logger.error(f"Unexpected error: {e}")
        
        # Fallback
        return {
            "project_name": "Not Found",
            "tool_no": "Not Found",
            "unit_no": "Not Found",
            "employee_name": "Not Found",
            "employee_id": "Not Found",
            "date_checked": "Not Found",
            "quality_source": "Not Found"
        }


# Alias for compatibility with step6 script
LlamaCppVLM = OllamaVLM