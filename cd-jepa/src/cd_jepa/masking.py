from collections.abc import Sequence

from PIL import Image, ImageDraw

Box = tuple[float, float, float, float]


def clip_unit(value: float) -> float:
    return max(0.0, min(1.0, value))


def box_area(box: Sequence[float]) -> float:
    width = max(0.0, float(box[2]) - float(box[0]))
    height = max(0.0, float(box[3]) - float(box[1]))
    return width * height


def box_containment(inner: Sequence[float], outer: Sequence[float]) -> float:
    inner_area = box_area(inner)
    if inner_area <= 0.0:
        return 0.0
    ix1 = max(float(inner[0]), float(outer[0]))
    iy1 = max(float(inner[1]), float(outer[1]))
    ix2 = min(float(inner[2]), float(outer[2]))
    iy2 = min(float(inner[3]), float(outer[3]))
    inter_area = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    return inter_area / inner_area


def assign_text_to_panel(
    text_box: Sequence[float],
    panel_boxes: Sequence[Sequence[float]],
    min_containment: float = 0.5,
) -> int | None:
    best_panel: int | None = None
    best_score = 0.0
    for idx, panel_box in enumerate(panel_boxes):
        score = box_containment(text_box, panel_box)
        if score > best_score:
            best_score = score
            best_panel = idx
    if best_score < min_containment:
        return None
    return best_panel


def normalize_box_to_panel(box: Sequence[float], panel_box: Sequence[float]) -> Box | None:
    px1, py1, px2, py2 = (
        float(panel_box[0]),
        float(panel_box[1]),
        float(panel_box[2]),
        float(panel_box[3]),
    )
    pw = px2 - px1
    ph = py2 - py1
    if pw <= 0.0 or ph <= 0.0:
        return None
    nx1 = clip_unit((float(box[0]) - px1) / pw)
    ny1 = clip_unit((float(box[1]) - py1) / ph)
    nx2 = clip_unit((float(box[2]) - px1) / pw)
    ny2 = clip_unit((float(box[3]) - py1) / ph)
    if nx2 <= nx1 or ny2 <= ny1:
        return None
    return (nx1, ny1, nx2, ny2)


def pad_normalized_box(box: Sequence[float], pad_frac: float = 0.08) -> Box:
    x1, y1, x2, y2 = float(box[0]), float(box[1]), float(box[2]), float(box[3])
    dx = (x2 - x1) * pad_frac
    dy = (y2 - y1) * pad_frac
    return (
        clip_unit(x1 - dx),
        clip_unit(y1 - dy),
        clip_unit(x2 + dx),
        clip_unit(y2 + dy),
    )


def mask_panel_boxes(
    image: Image.Image,
    boxes_norm: Sequence[Sequence[float]],
    pad_frac: float = 0.08,
    fill: tuple[int, int, int] = (255, 255, 255),
) -> Image.Image:
    masked = image.copy()
    width, height = masked.size
    draw = ImageDraw.Draw(masked)
    for box in boxes_norm:
        px1, py1, px2, py2 = pad_normalized_box(box, pad_frac=pad_frac)
        x1 = int(round(px1 * width))
        y1 = int(round(py1 * height))
        x2 = int(round(px2 * width))
        y2 = int(round(py2 * height))
        draw.rectangle((x1, y1, x2, y2), fill=fill)
    return masked


def crop_padded_box(
    image: Image.Image,
    box_norm: Sequence[float],
    pad_frac: float = 0.08,
) -> Image.Image:
    width, height = image.size
    px1, py1, px2, py2 = pad_normalized_box(box_norm, pad_frac=pad_frac)
    x1 = max(0, int(round(px1 * width)))
    y1 = max(0, int(round(py1 * height)))
    x2 = min(width, max(x1 + 1, int(round(px2 * width))))
    y2 = min(height, max(y1 + 1, int(round(py2 * height))))
    return image.crop((x1, y1, x2, y2))
