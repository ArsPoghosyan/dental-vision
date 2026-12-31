"""FDI two-digit tooth notation: quadrant (1-4) followed by position from the midline (1-8).

Quadrants are named from the patient's side. A panoramic X-ray is viewed facing the patient,
so quadrants 1 (upper right) and 4 (lower right) appear on the left of the image.
"""

QUADRANTS = range(1, 5)
POSITIONS = range(1, 9)


def to_fdi(quadrant: int, position: int) -> int:
    """Combine a quadrant and a position: ``to_fdi(3, 6) == 36``."""
    if quadrant not in QUADRANTS or position not in POSITIONS:
        raise ValueError(f"no permanent tooth at quadrant {quadrant}, position {position}")
    return 10 * quadrant + position


FDI_TEETH = tuple(to_fdi(q, p) for q in QUADRANTS for p in POSITIONS)
