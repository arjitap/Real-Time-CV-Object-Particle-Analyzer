import cv2
import numpy as np
import pandas as pd

_yolo_model = None


def _load_yolo_model(model_name: str = "yolov8n-seg.pt"):
    """Load and cache the pre-trained YOLOv8-seg model."""
    global _yolo_model
    if _yolo_model is None:
        from ultralytics import YOLO

        _yolo_model = YOLO(model_name)
    return _yolo_model


def segment_watershed(
    image_bgr: np.ndarray,
    fg_ratio: float = 0.35,
    min_area_px: int = 150,
    dark_objects: bool = True,
) -> list[np.ndarray]:
    """Detect and separate touching particles using OpenCV Watershed."""
    if image_bgr is None or image_bgr.size == 0:
        raise ValueError("Input image is empty.")

    # 1. Convert to grayscale and soften pixel noise
    gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)

    # 2. Automatic black-and-white threshold (Otsu)
    thresh_flag = cv2.THRESH_BINARY_INV if dark_objects else cv2.THRESH_BINARY
    _, binary = cv2.threshold(blurred, 0, 255, thresh_flag + cv2.THRESH_OTSU)

    # 3. Remove tiny dust specks with morphological opening
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    cleaned = cv2.morphologyEx(binary, cv2.MORPH_OPEN, kernel, iterations=2)

    # 4. Find sure background and sure foreground seeds
    sure_bg = cv2.dilate(cleaned, kernel, iterations=3)
    dist = cv2.distanceTransform(cleaned, cv2.DIST_L2, 5)
    if dist.max() == 0:
        return []

    _, sure_fg = cv2.threshold(dist, fg_ratio * dist.max(), 255, 0)
    sure_fg = np.uint8(sure_fg)
    unknown = cv2.subtract(sure_bg, sure_fg)

    # 5. Label seeds (0 = unknown, 1 = background, 2+ = individual particles)
    _, markers = cv2.connectedComponents(sure_fg)
    markers = markers + 1
    markers[unknown == 255] = 0

    markers = cv2.watershed(image_bgr.copy(), markers)

    # 6. Extract one clean contour per detected particle label
    contours: list[np.ndarray] = []
    for label_id in np.unique(markers):
        if label_id < 2:  # Skip boundary (-1), unknown (0), and background (1)
            continue

        mask = np.uint8(markers == label_id) * 255
        found, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if not found:
            continue

        contour = max(found, key=cv2.contourArea)
        if cv2.contourArea(contour) >= min_area_px:
            contours.append(contour)

    return contours


def segment_yolo(
    image_bgr: np.ndarray,
    conf_threshold: float = 0.25,
    min_area_px: int = 150,
    model_name: str = "yolov8n-seg.pt",
) -> tuple[list[np.ndarray], list[str]]:
    """Detect and segment everyday objects using pre-trained YOLOv8-seg."""
    if image_bgr is None or image_bgr.size == 0:
        raise ValueError("Input image is empty.")

    model = _load_yolo_model(model_name)
    result = model.predict(source=image_bgr, conf=conf_threshold, verbose=False)[0]

    if result.masks is None or result.boxes is None:
        return [], []

    class_ids = result.boxes.cls.cpu().numpy().astype(int)
    scores = result.boxes.conf.cpu().numpy()
    class_names = result.names

    contours: list[np.ndarray] = []
    labels: list[str] = []

    for polygon, class_id, score in zip(result.masks.xy, class_ids, scores):
        if len(polygon) < 3:
            continue

        contour = np.round(polygon).astype(np.int32).reshape((-1, 1, 2))
        if cv2.contourArea(contour) < min_area_px:
            continue

        contours.append(contour)
        labels.append(f"{class_names[int(class_id)]} ({score:.2f})")

    return contours, labels


def draw_annotations(
    image_bgr: np.ndarray,
    contours: list[np.ndarray],
    metrics_df: pd.DataFrame | None = None,
    labels: list[str] | None = None,
) -> np.ndarray:
    """Draw detected outlines, object IDs, and optional class labels."""
    annotated = image_bgr.copy()
    cv2.drawContours(annotated, contours, -1, (0, 220, 0), 2)

    if metrics_df is not None and not metrics_df.empty:
        for idx, (_, row) in enumerate(metrics_df.iterrows()):
            text = f"#{int(row['object_id'])}"
            if labels is not None and idx < len(labels):
                text = f"{text} {labels[idx]}"

            cx = int(row["center_x"])
            cy = int(row["center_y"])
            cv2.circle(annotated, (cx, cy), 3, (0, 0, 255), -1)
            cv2.putText(
                annotated,
                text,
                (cx - 10, cy - 8),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                (0, 0, 255),
                2,
                cv2.LINE_AA,
            )

    return annotated


if __name__ == "__main__":
    from pathlib import Path
    from src.metrics import measure_all_objects

    sample_dir = Path("sample_images")
    image_paths = sorted(
        p for p in sample_dir.iterdir() if p.suffix.lower() in {".png", ".jpg", ".jpeg"}
    )

    print("--- Watershed Test (fg_ratio=0.35) ---")
    for path in image_paths:
        img = cv2.imread(str(path))
        if img is None:
            continue
        contours = segment_watershed(img, fg_ratio=0.35)
        df = measure_all_objects(contours, microns_per_pixel=1.0)
        avg_d = df["equiv_diameter_px"].mean() if not df.empty else 0.0
        print(f"{path.name}: {len(df)} objects | avg diameter = {avg_d:.1f} px")

    print("\n--- YOLOv8-seg Test (conf=0.25) ---")
    real_photos = [
        p for p in image_paths if not p.name.startswith(("01_", "02_", "03_", "04_"))
    ]
    test_targets = real_photos if real_photos else image_paths[:1]

    if not real_photos:
        print(
            "Note: No everyday object photo in sample_images/ yet. "
            "Testing YOLO on 01_clean_particles.png just to confirm the model loads."
        )

    saved_preview = False
    for path in test_targets:
        img = cv2.imread(str(path))
        if img is None:
            continue
        contours, labels = segment_yolo(img, conf_threshold=0.25)
        df = measure_all_objects(contours, microns_per_pixel=1.0)
        print(f"{path.name}: {len(df)} objects | labels = {labels}")

        if contours and not saved_preview:
            preview = draw_annotations(img, contours, df, labels=labels)
            cv2.imwrite("yolo_preview.png", preview)
            saved_preview = True
            print("Saved yolo_preview.png")