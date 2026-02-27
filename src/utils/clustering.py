"""
Clustering Utilities
Groups nearby marks into logical clusters
"""

import numpy as np
from typing import List, Dict, Tuple
from sklearn.cluster import DBSCAN
from loguru import logger


class MarkClusterer:
    """Clusters marks based on spatial proximity"""
    
    def __init__(self, radius: int = 350, min_samples: int = 1):
        """
        Initialize clusterer
        
        Args:
            radius: Maximum distance between marks in same cluster (pixels)
            min_samples: Minimum marks to form cluster (1 = single marks OK)
        """
        self.radius = radius
        self.min_samples = min_samples
    
    def cluster_marks(self, marks: List[Dict], slide_name: str = None) -> List[Dict]:
        """
        Cluster marks based on spatial proximity
        
        Args:
            marks: List of mark detections with 'center' and 'bbox'
            slide_name: Slide name for creating globally unique cluster IDs
        
        Returns:
            List of cluster dictionaries
        """
        if not marks:
            return []
        
        # Extract centers for clustering
        centers = np.array([m['center'] for m in marks])
        
        # Use DBSCAN for clustering
        clustering = DBSCAN(
            eps=self.radius,
            min_samples=self.min_samples,
            metric='euclidean'
        ).fit(centers)
        
        labels = clustering.labels_
        
        # Group marks by cluster
        clusters_dict = {}
        for idx, label in enumerate(labels):
            if label == -1:
                # Noise point - create its own cluster
                label = f"singleton_{idx}"
            
            if label not in clusters_dict:
                clusters_dict[label] = []
            
            clusters_dict[label].append(marks[idx])
        
        # Create cluster objects
        clusters = []
        for cluster_idx, (label, cluster_marks) in enumerate(clusters_dict.items()):
            cluster = self._create_cluster(cluster_idx, cluster_marks, slide_name)
            clusters.append(cluster)
        
        logger.info(f"Clustered {len(marks)} marks into {len(clusters)} clusters")
        
        return clusters
    
    def _create_cluster(self, cluster_idx: int, marks: List[Dict], slide_name: str = None) -> Dict:
        """Create cluster object from marks"""
        
        # Calculate combined bounding box
        all_x1 = [m['bbox'][0] for m in marks]
        all_y1 = [m['bbox'][1] for m in marks]
        all_x2 = [m['bbox'][0] + m['bbox'][2] for m in marks]
        all_y2 = [m['bbox'][1] + m['bbox'][3] for m in marks]
        
        bbox_x = min(all_x1)
        bbox_y = min(all_y1)
        bbox_w = max(all_x2) - bbox_x
        bbox_h = max(all_y2) - bbox_y
        
        # Calculate center
        center_x = bbox_x + bbox_w // 2
        center_y = bbox_y + bbox_h // 2
        
        # Calculate area
        area = bbox_w * bbox_h
        
        # Get mark IDs
        mark_ids = [m['mark_id'] for m in marks]
        
        # Create globally unique cluster ID
        if slide_name:
            cluster_id = f"{slide_name}_cluster_{cluster_idx + 1:03d}"
        else:
            cluster_id = f"cluster_{cluster_idx + 1:03d}"
        
        cluster = {
            'cluster_id': cluster_id,
            'mark_ids': mark_ids,
            'mark_count': len(marks),
            'bbox': [bbox_x, bbox_y, bbox_w, bbox_h],
            'center': [center_x, center_y],
            'area': area,
            'marks': marks  # Keep original marks
        }
        
        return cluster
    
    def calculate_cluster_stats(self, clusters: List[Dict]) -> Dict:
        """Calculate statistics about clusters"""
        
        if not clusters:
            return {}
        
        mark_counts = [c['mark_count'] for c in clusters]
        areas = [c['area'] for c in clusters]
        
        stats = {
            'total_clusters': len(clusters),
            'total_marks': sum(mark_counts),
            'avg_marks_per_cluster': np.mean(mark_counts),
            'max_marks_in_cluster': max(mark_counts),
            'min_marks_in_cluster': min(mark_counts),
            'avg_cluster_area': np.mean(areas),
            'singleton_clusters': sum(1 for c in mark_counts if c == 1),
            'multi_mark_clusters': sum(1 for c in mark_counts if c > 1)
        }
        
        return stats