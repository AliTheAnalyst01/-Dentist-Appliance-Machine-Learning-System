"""
Quadrant Consistency Enforcement Module

This module ensures that all teeth within the same quadrant have consistent
target values (offset, undercut, thickness, embrasure) using majority voting.
"""

from collections import Counter
import logging

logger = logging.getLogger(__name__)


def enforce_quadrant_consistency(results: list[dict], quadrant: str) -> list[dict]:
    """Enforce consistency within a quadrant - all teeth should have same target values.
    
    Logic:
    1. Collect all predictions for each target (offset, undercut, thickness, embrasure)
    2. For each target, find the most common value (majority vote)
    3. Apply the consensus value to ALL teeth in the quadrant
    
    Example:
        If quadrant MXR has 4 teeth with predictions:
        - Tooth 2: offset=0.05, thickness=1.0, embrasure=3
        - Tooth 3: offset=0.05, thickness=1.1, embrasure=3  
        - Tooth 4: offset=0.05, thickness=1.0, embrasure=3
        - Tooth 5: offset=0.07, thickness=1.0, embrasure=4
        
        Consensus (majority vote):
        - offset: 0.05 (3 votes vs 1 vote for 0.07)
        - thickness: 1.0 (3 votes vs 1 vote for 1.1)
        - embrasure: 3 (3 votes vs 1 vote for 4)
        
        All 4 teeth will be updated to: offset=0.05, thickness=1.0, embrasure=3
    
    Args:
        results: List of prediction results for teeth in this quadrant
        quadrant: Quadrant name (MXR, MXL, MDR, MDL)
    
    Returns:
        Updated results with consistent target values across all teeth
    """
    if not results:
        return results
    
    logger.info(f"Enforcing quadrant consistency for {quadrant} ({len(results)} teeth)")
    
    # Collect all predictions for this quadrant
    target_keys = ['offset', 'undercut', 'thickness', 'embrasure']
    target_votes = {key: [] for key in target_keys}
    
    # Gather all predicted values
    for result in results:
        if result.get('prediction'):
            pred = result['prediction']
            for key in target_keys:
                if key in pred:
                    target_votes[key].append(pred[key])
    
    # Find majority value for each target (mode)
    consensus_values = {}
    
    for key, values in target_votes.items():
        if values:
            # Count occurrences
            counter = Counter(values)
            # Get most common value (majority vote)
            most_common_value, count = counter.most_common(1)[0]
            consensus_values[key] = most_common_value
            
            # Log if there was disagreement
            if len(counter) > 1:
                logger.info(
                    f"  {key}: {len(counter)} different values found. "
                    f"Using majority: {most_common_value} ({count}/{len(values)} teeth). "
                    f"Distribution: {dict(counter)}"
                )
            else:
                logger.info(f"  {key}: All teeth agree on {most_common_value}")
    
    # Apply consensus values to all teeth in this quadrant
    changes_made = 0
    for result in results:
        if result.get('prediction'):
            original_pred = result['prediction'].copy()
            for key, consensus_value in consensus_values.items():
                if key in result['prediction']:
                    result['prediction'][key] = consensus_value
            
            # Check if values were changed
            changed = any(
                original_pred.get(k) != result['prediction'].get(k) 
                for k in consensus_values.keys()
            )
            if changed:
                changes_made += 1
                logger.debug(
                    f"  Tooth {result['input'].get('tooth_label', '?')}: "
                    f"Updated to consensus values"
                )
    
    logger.info(
        f"✓ Quadrant consistency enforced for {quadrant}: {consensus_values}. "
        f"Updated {changes_made}/{len(results)} teeth."
    )
    
    return results
