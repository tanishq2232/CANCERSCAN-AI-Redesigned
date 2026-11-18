from PIL import Image

CANVAS_SIZE = 224
CONTENT_SIZE = 200


def resize_with_padding(image):
    # Convert image to RGB
    image = image.convert("RGB")

    # Resize proportionally without stretching
    image.thumbnail(
        (CONTENT_SIZE, CONTENT_SIZE),
        Image.Resampling.LANCZOS
    )

    # Create black canvas
    canvas = Image.new(
        "RGB",
        (CANVAS_SIZE, CANVAS_SIZE),
        (0, 0, 0)
    )

    # Center the image on the canvas
    x = (CANVAS_SIZE - image.width) // 2
    y = (CANVAS_SIZE - image.height) // 2

    canvas.paste(image, (x, y))

    return canvas