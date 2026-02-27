"""
Step 6: VLM Classification using llama.cpp (CPU)
Pure VLM approach - no OCR
"""

import sys
import json
import csv
from pathlib import Path
from loguru import logger
import argparse
from datetime import datetime

sys.path.append(str(Path(__file__).parent.parent))

# Import will be done after path setup
def import_vlm():
    """Import VLM wrapper"""
    try:
        from src.utils.llamacpp_vlm import LlamaCppVLM
        return LlamaCppVLM
    except ImportError as e:
        logger.error(f"Failed to import VLM: {e}")
        sys.exit(1)


def process_vlm_queue(
    vlm_queue_json: str,
    crops_dir: str,
    model_path: str,
    #mmproj_path: str,
    llama_cpp_dir: str,
    first_slide_path: str = None
):
    """
    Process VLM queue - classify all crops
    
    Args:
        vlm_queue_json: Path to vlm_queue.json
        crops_dir: Directory with crop images
        model_path: Path to GGUF model
        mmproj_path: Path to mmproj
        llama_cpp_dir: Path to llama.cpp directory
        first_slide_path: Path to first slide for metadata extraction
    """
    
    logger.info(f"📋 Processing VLM queue: {vlm_queue_json}")
    
    # Load VLM queue
    with open(vlm_queue_json, 'r') as f:
        vlm_queue = json.load(f)
    
    logger.info(f"📊 VLM queue has {len(vlm_queue)} candidates")
    
    # Initialize VLM
    LlamaCppVLM = import_vlm()
    vlm = LlamaCppVLM(
        model_path=model_path,
        #mmproj_path=mmproj_path,
        llama_cpp_dir=llama_cpp_dir
    )
    
    # Extract metadata if first slide provided
    metadata = {}
    if first_slide_path and Path(first_slide_path).exists():
        logger.info(f"📝 Extracting metadata from: {first_slide_path}")
        metadata = vlm.extract_metadata(first_slide_path)
        logger.info(f"✅ Metadata extracted: {metadata.get('project_name', 'N/A')}")
    
    # Process each crop
    results = []
    start_time = datetime.now()
    
    for idx, candidate in enumerate(vlm_queue, 1):
        cluster_id = candidate['cluster_id']
        
        # Find crop image
        crop_path = Path(crops_dir) / f"{cluster_id}.png"
        
        if not crop_path.exists():
            logger.error(f"❌ Crop not found: {crop_path}")
            continue
        
        logger.info(f"[{idx}/{len(vlm_queue)}] 🔍 Classifying: {cluster_id}")
        
        # Classify with VLM
        result = vlm.classify_error(str(crop_path))
        
        # Add metadata
        result['cluster_id'] = cluster_id
        result['slide'] = candidate['slide']
        result['crop_path'] = str(crop_path)
        result['quality_score'] = candidate.get('quality_score', 0)
        
        results.append(result)
        
        logger.info(f"✅ {cluster_id}: {result['error_category']} - {result['severity']}")
    
    # Calculate time
    elapsed = (datetime.now() - start_time).total_seconds()
    avg_time = elapsed / len(results) if results else 0
    
    logger.info(f"⏱️  Total time: {elapsed:.1f}s (avg {avg_time:.1f}s/image)")
    
    # Save results
    output_dir = Path(vlm_queue_json).parent
    results_json = output_dir / "vlm_results.json"
    
    with open(results_json, 'w') as f:
        json.dump({
            'metadata': metadata,
            'results': results,
            'stats': {
                'total': len(results),
                'elapsed_seconds': elapsed,
                'avg_seconds_per_image': avg_time
            }
        }, f, indent=2)
    
    logger.info(f"💾 Saved VLM results: {results_json}")
    
    # Update candidates.csv
    update_candidates_csv(output_dir / "candidates.csv", results)
    
    return results, metadata


def update_candidates_csv(csv_path: Path, vlm_results: list):
    """Update candidates.csv with VLM results"""
    
    if not csv_path.exists():
        logger.warning("candidates.csv not found")
        return
    
    # Create lookup
    results_dict = {r['cluster_id']: r for r in vlm_results}
    
    # Read CSV
    rows = []
    with open(csv_path, 'r', encoding='utf-8') as f:
        reader = csv.DictReader(f)
        fieldnames = list(reader.fieldnames)
        
        # Add new columns
        new_cols = ['vlm_category', 'vlm_description', 'vlm_severity']
        for col in new_cols:
            if col not in fieldnames:
                fieldnames.append(col)
        
        for row in reader:
            cluster_id = row['cluster_id']
            
            if cluster_id in results_dict:
                result = results_dict[cluster_id]
                row['vlm_category'] = result.get('error_category', '')
                row['vlm_description'] = result.get('description', '')
                row['vlm_severity'] = result.get('severity', '')
                row['vlm_status'] = 'completed'
            
            rows.append(row)
    
    # Write back
    with open(csv_path, 'w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    
    logger.info(f"✅ Updated candidates.csv with {len(results_dict)} VLM results")


def main():
    parser = argparse.ArgumentParser(description="VLM classification using llama.cpp (CPU)")
    parser.add_argument("vlm_queue", help="Path to vlm_queue.json")
    parser.add_argument("crops_dir", help="Directory with crop images")
    parser.add_argument("-m", "--model", default="models/llava-v1.6-mistral-7b.Q4_K_M.gguf")
    #parser.add_argument("--mmproj", default="models/mmproj-model-f16.gguf")
    parser.add_argument("--llama-cpp", default="llama.cpp", help="Path to llama.cpp directory")
    parser.add_argument("--first-slide", help="Path to first slide for metadata extraction")
    parser.add_argument("-v", "--verbose", action="store_true")
    
    args = parser.parse_args()
    
    # Setup logging
    logger.remove()
    if args.verbose:
        logger.add(sys.stderr, level="DEBUG", format="<green>{time:HH:mm:ss}</green> | <level>{message}</level>")
    else:
        logger.add(sys.stderr, level="INFO", format="<green>{time:HH:mm:ss}</green> | <level>{message}</level>")
    
    logger.info("🚀 Starting VLM classification (CPU mode)")
    
    # Process
    results, metadata = process_vlm_queue(
        args.vlm_queue,
        args.crops_dir,
        args.model,
        #args.mmproj,
        args.llama_cpp,
        args.first_slide
    )
    
    # Summary
    print(f"\n{'='*60}")
    print(f"✅ VLM Classification Complete!")
    print(f"{'='*60}")
    print(f"📊 Processed: {len(results)} crops")
    print(f"📁 Results: {Path(args.vlm_queue).parent}/vlm_results.json")
    
    if metadata:
        print(f"\n📝 Extracted Metadata:")
        print(f"   Project: {metadata.get('project_name', 'N/A')}")
        print(f"   Tool No: {metadata.get('tool_no', 'N/A')}")
        print(f"   Unit No: {metadata.get('unit_no', 'N/A')}")
    
    # Category breakdown
    categories = {}
    for r in results:
        cat = r.get('error_category', 'Unknown')
        categories[cat] = categories.get(cat, 0) + 1
    
    print(f"\n📈 Error Categories:")
    for cat, count in sorted(categories.items(), key=lambda x: x[1], reverse=True):
        print(f"   {cat}: {count}")
    
    print(f"\n🎯 Next: Run Step 7 to generate Excel report")


if __name__ == "__main__":
    main()

'''# WRONG (will produce incorrect output)
llama-cli -m model.gguf --image photo.png -p "describe"

# CORRECT (use --jinja flag)
llama-cli -m model.gguf --image photo.png -p "describe" --jinja 
'''

#python src\step6_vlm_classification.py output\routing\2D-QC_T100309-U06-LR-001_SM_With-short-Codes\vlm_queue.json output\crops\routing\ -v