"""
Routing Decision Logic
Determines where each cluster should be routed (SKIP/MERGE/VLM)
"""

import numpy as np
from typing import Dict, List, Tuple
from loguru import logger


class ClusterRouter:
    """Makes routing decisions for clusters"""
    
    def __init__(self, config: Dict):
        """
        Initialize router with configuration
        
        Args:
            config: Routing configuration dictionary
        """
        self.config = config
        self.quality_threshold = config.get('quality_threshold', 40)
        self.quality_vlm_threshold = config.get('quality_vlm_threshold', 50)
        self.text_required = config.get('text_required_for_low_quality', True)
        self.min_area = config.get('min_area', 5000)
        self.merge_distance = config.get('merge_distance_threshold', 200)
    
    def route_cluster(
        self,
        cluster: Dict,
        quality_score: float,
        has_text: bool,
        text_confidence: float,
        all_clusters: List[Dict] = None
    ) -> Tuple[str, str]:
        """
        Determine routing for a cluster
        
        Args:
            cluster: Cluster dictionary
            quality_score: Quality assessment score (0-100)
            has_text: Whether text was detected nearby
            text_confidence: OCR confidence (0-1)
            all_clusters: List of all clusters (for duplicate detection)
        
        Returns:
            (route, reason) - route is one of: SKIP, MERGE, VLM
        """
        
        # Gate 1: Minimum quality threshold
        if quality_score < self.quality_threshold:
            return "SKIP", f"Quality too low ({quality_score:.1f} < {self.quality_threshold})"
        
        # Gate 2: Very small clusters without text
        if cluster['area'] < self.min_area and not has_text:
            return "SKIP", f"Too small ({cluster['area']} px²) with no text context"
        
        # Gate 3: Single tiny mark with no text
        if cluster['mark_count'] == 1 and cluster['area'] < 3000 and not has_text:
            return "SKIP", "Single small mark without context"
        
        # Gate 4: Low quality but has good text
        if quality_score < self.quality_vlm_threshold:
            if has_text and text_confidence > 0.6:
                return "VLM", f"Acceptable quality ({quality_score:.1f}) + high-confidence text"
            else:
                return "SKIP", f"Quality borderline ({quality_score:.1f}) without strong text"
        
        # Gate 5: Check for duplicates/overlaps (if provided)
        if all_clusters and len(all_clusters) > 1:
            for other in all_clusters:
                if other['cluster_id'] == cluster['cluster_id']:
                    continue
                
                # Check if clusters are very close
                distance = self._calculate_distance(cluster['center'], other['center'])
                if distance < self.merge_distance:
                    # Check if other cluster already routed to VLM
                    if other.get('route') == 'VLM':
                        return "MERGE", f"Too close to {other['cluster_id']} (already in VLM queue)"
        
        # Passed all gates - route to VLM
        if has_text:
            return "VLM", f"High quality ({quality_score:.1f}) with text context"
        else:
            return "VLM", f"High quality ({quality_score:.1f}) solid mark"
    
    def _calculate_distance(self, center1: List[int], center2: List[int]) -> float:
        """Calculate Euclidean distance between two centers"""
        return np.sqrt((center1[0] - center2[0])**2 + (center1[1] - center2[1])**2)
    
    def calculate_routing_stats(self, routed_clusters: List[Dict]) -> Dict:
        """Calculate statistics about routing decisions"""
        
        routes = [c.get('route', 'UNKNOWN') for c in routed_clusters]
        
        stats = {
            'total_clusters': len(routed_clusters),
            'routed_to_vlm': routes.count('VLM'),
            'skipped': routes.count('SKIP'),
            'merged': routes.count('MERGE'),
            'vlm_percentage': (routes.count('VLM') / len(routed_clusters) * 100) if routed_clusters else 0
        }
        
        # Breakdown by reason
        skip_reasons = {}
        vlm_reasons = {}
        
        for cluster in routed_clusters:
            route = cluster.get('route')
            reason = cluster.get('route_reason', 'Unknown')
            
            if route == 'SKIP':
                skip_reasons[reason] = skip_reasons.get(reason, 0) + 1
            elif route == 'VLM':
                vlm_reasons[reason] = vlm_reasons.get(reason, 0) + 1
        
        stats['skip_reasons'] = skip_reasons
        stats['vlm_reasons'] = vlm_reasons
        
        return stats