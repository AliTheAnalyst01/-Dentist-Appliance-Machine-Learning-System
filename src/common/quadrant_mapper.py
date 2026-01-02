"""Quadrant mapper utility to extract tooth numbers and map to quadrants."""

import re
from typing import Optional


# Quadrant to tooth number mapping
QUADRANT_TO_TEETH = {
    "MXR": [2, 3, 4, 5],      # Maxillary Right
    "MXL": [12, 13, 14, 15],  # Maxillary Left
    "MDR": [18, 19, 20, 21],  # Mandibular Right
    "MDL": [28, 29, 30, 31],  # Mandibular Left
}

# Reverse mapping: tooth number to quadrant
TOOTH_TO_QUADRANT = {}
for quadrant, teeth in QUADRANT_TO_TEETH.items():
    for tooth in teeth:
        TOOTH_TO_QUADRANT[tooth] = quadrant


def extract_tooth_number(tooth_label: str) -> Optional[int]:
    """Extract tooth number from tooth_label string.
    
    Examples:
        "(2) Central Incisor" -> 2
        "(12) 1st bicuspid" -> 12
        "Tooth 3" -> 3
    """
    if not tooth_label:
        return None
    
    # Try to find number in parentheses first: (2), (12), etc.
    match = re.search(r'\((\d+)\)', tooth_label)
    if match:
        return int(match.group(1))
    
    # Try to find standalone number
    match = re.search(r'\b(\d+)\b', tooth_label)
    if match:
        return int(match.group(1))
    
    return None


def map_to_quadrant(tooth_label: str) -> Optional[str]:
    """Map tooth_label to quadrant (MXR, MXL, MDR, MDL).
    
    Args:
        tooth_label: String like "(2) Central Incisor" or "Tooth 12"
        
    Returns:
        Quadrant code (MXR, MXL, MDR, MDL) or None if not found
    """
    tooth_num = extract_tooth_number(tooth_label)
    if tooth_num is None:
        return None
    
    return TOOTH_TO_QUADRANT.get(tooth_num)


def detect_quadrants(tooth_labels: list[str]) -> dict[str, list[int]]:
    """Detect which quadrants are present in a list of tooth labels.
    
    Args:
        tooth_labels: List of tooth label strings
        
    Returns:
        Dictionary mapping quadrant to list of tooth numbers found
        Example: {"MXR": [2, 3], "MXL": [12, 13]}
    """
    quadrant_teeth = {q: [] for q in QUADRANT_TO_TEETH.keys()}
    
    for label in tooth_labels:
        tooth_num = extract_tooth_number(label)
        if tooth_num:
            quadrant = map_to_quadrant(label)
            if quadrant and tooth_num in QUADRANT_TO_TEETH[quadrant]:
                quadrant_teeth[quadrant].append(tooth_num)
    
    # Remove empty quadrants
    return {q: teeth for q, teeth in quadrant_teeth.items() if teeth}
