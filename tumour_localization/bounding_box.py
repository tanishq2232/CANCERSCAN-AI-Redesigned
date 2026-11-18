
import numpy as np
from PIL import Image, ImageDraw
from scipy import ndimage


def generate_bounding_box(
    cam,
    original_image,
    threshold=0.75
):
    cam = np.asarray(cam, dtype=np.float32)

    # Normalize activation map
    cam_min = cam.min()
    cam_max = cam.max()

    if cam_max <= cam_min:
        return None, None

    cam = (cam - cam_min) / (cam_max - cam_min)

    # Select only high-activation pixels
    mask = cam >= threshold

    if not mask.any():
        return None, None

    # Identify connected regions
    structure = np.ones((3, 3), dtype=np.uint8)
    labeled, num_features = ndimage.label(
        mask,
        structure=structure
    )

    if num_features == 0:
        return None, None

    # Find the largest connected activation region
    component_sizes = np.bincount(labeled.ravel())
    component_sizes[0] = 0

    largest_component = component_sizes.argmax()
    component = labeled == largest_component

    y_indices, x_indices = np.where(component)

    xmin = int(x_indices.min())
    ymin = int(y_indices.min())
    xmax = int(x_indices.max()) + 1
    ymax = int(y_indices.max()) + 1

    width = xmax - xmin
    height = ymax - ymin
    area = width * height

    # Draw bounding box
    boxed_image = original_image.convert("RGB").copy()
    draw = ImageDraw.Draw(boxed_image)

    draw.rectangle(
        (xmin, ymin, xmax - 1, ymax - 1),
        outline="red",
        width=max(2, boxed_image.width // 250)
    )

    size_info = {
        "width_pixels": width,
        "height_pixels": height,
        "area_pixels": area
    }

    return boxed_image, size_info
