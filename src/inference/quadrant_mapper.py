"""Utilities for mapping tooth numbers to dental quadrants."""

import re
from typing import Literal


def parse_tooth_number(tooth_label: str) -> int | None:
    """Extract tooth number from tooth_label string.
    
    Handles formats like:
    - "(2) 2nd molar (12-yr molar)" -> 2
    - "(12) 2nd molar" -> 12
    - "2nd molar" -> None (if no number in parentheses)
    
    Args:
        tooth_label: Tooth label string from input data.
        
    Returns:
        Tooth number as integer, or None if not found.
    """
    if not tooth_label or not isinstance(tooth_label, str):
        return None
    
    # Match first number in parentheses: (2), (12), etc.
    match = re.search(r"\((\d+)\)", tooth_label)
    if match:
        try:
            return int(match.group(1))
        except ValueError:
            return None
    
    return None


def map_tooth_to_quadrant(tooth_number: int) -> Literal["MXR", "MXL", "MDR", "MDL"] | None:
    """Map tooth number to dental quadrant.
    
    Mapping:
    - MXR (Right Maxillary): Teeth 2, 3, 4, 5
    - MXL (Left Maxillary): Teeth 12, 13, 14, 15
    - MDR (Right Mandibular): Teeth 18, 19, 20, 21
    - MDL (Left Mandibular): Teeth 28, 29, 30, 31
    
    Args:
        tooth_number: Tooth number to map.
        
    Returns:
        Quadrant identifier or None if not mapped.
    """
    if tooth_number is None:
        return None
    
    quadrant_map = {
        # MXR - Right Maxillary
        2: "MXR",
        3: "MXR",
        4: "MXR",
        5: "MXR",
        # MXL - Left Maxillary
        12: "MXL",
        13: "MXL",
        14: "MXL",
        15: "MXL",
        # MDR - Right Mandibular
        18: "MDR",
        19: "MDR",
        20: "MDR",
        21: "MDR",
        # MDL - Left Mandibular
        28: "MDL",
        29: "MDL",
        30: "MDL",
        31: "MDL",
    }
    
    return quadrant_map.get(tooth_number)


def get_quadrant_from_tooth_label(tooth_label: str) -> Literal["MXR", "MXL", "MDR", "MDL"] | None:
    """Extract quadrant from tooth_label string.
    
    Convenience function that combines parse_tooth_number and map_tooth_to_quadrant.
    
    Args:
        tooth_label: Tooth label string from input data.
        
    Returns:
        Quadrant identifier or None if not found.
    """
    tooth_number = parse_tooth_number(tooth_label)
    if tooth_number is None:
        return None
    return map_tooth_to_quadrant(tooth_number)

