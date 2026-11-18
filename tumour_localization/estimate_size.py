
def estimate_size(xmin, ymin, xmax, ymax):
    width = max(0, xmax - xmin)
    height = max(0, ymax - ymin)
    area = width * height

    return {
        "width_pixels": width,
        "height_pixels": height,
        "area_pixels": area
    }