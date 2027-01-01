import math
import cv2
import numpy as np
import pandas as pd


def measure_contour(
    contour: np.ndarray,
    object_id: int,
    microns_per_pixel: float = 1.0,
) -> dict | None:
    """Compute size and shape metrics for a single object contour."""
    area_px = float(cv2.contourArea(contour))
    if area_px <= 0:
        return None

    # Diameter of a circle that has the exact same area
    equiv_diameter_px = 2.0 * math.sqrt(area_px / math.pi)

    # Tightest tilted box around the object (works even for slanted shapes)
    (cx, cy), (width, height), _angle = cv2.minAreaRect(contour)
    short_side = min(width, height)
    long_side = max(width, height)
    aspect_ratio = (long_side / short_side) if short_side > 0 else 1.0

    # Convert pixels to real-world microns (length by s, area by s^2)
    area_um2 = area_px * (microns_per_pixel ** 2)
    equiv_diameter_um = equiv_diameter_px * microns_per_pixel

    return {
        "object_id": object_id,
        "area_px": round(area_px, 2),
        "area_um2": round(area_um2, 2),
        "equiv_diameter_px": round(equiv_diameter_px, 2),
        "equiv_diameter_um": round(equiv_diameter_um, 2),
        "aspect_ratio": round(aspect_ratio, 2),
        "center_x": int(round(cx)),
        "center_y": int(round(cy)),
    }


def measure_all_objects(
    contours: list[np.ndarray],
    microns_per_pixel: float = 1.0,
) -> pd.DataFrame:
    """Measure every detected contour and return the results as a table."""
    columns = [
        "object_id",
        "area_px",
        "area_um2",
        "equiv_diameter_px",
        "equiv_diameter_um",
        "aspect_ratio",
        "center_x",
        "center_y",
    ]

    rows = []
    next_id = 1
    for contour in contours:
        result = measure_contour(contour, next_id, microns_per_pixel)
        if result is not None:
            rows.append(result)
            next_id += 1

    return pd.DataFrame(rows, columns=columns)


if __name__ == "__main__":
    # Quick self-test with 1 circle (radius 50 px) and 1 rectangle (100 x 40 px)
    canvas = np.zeros((300, 300), dtype=np.uint8)
    cv2.circle(canvas, (80, 90), 50, 255, -1)
    cv2.rectangle(canvas, (150, 180), (250, 220), 255, -1)

    test_contours, _ = cv2.findContours(
        canvas, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
    )

    # Pretend 1 pixel = 2.0 microns
    df = measure_all_objects(test_contours, microns_per_pixel=2.0)
    print(df.to_string(index=False))