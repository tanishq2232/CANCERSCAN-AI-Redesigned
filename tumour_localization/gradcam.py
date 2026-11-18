
import torch
import torch.nn.functional as F
import numpy as np
from PIL import Image


def generate_gradcam(model, input_tensor, original_image, target_class=None):
    """
    Generate Grad-CAM using ResNet18 layer4.

    input_tensor: preprocessed image [1, 3, 224, 224]
    original_image: original PIL image
    target_class: optional class index
    """

    model.eval()

    target_layer = model.layer4[-1]

    activations = {}

    def forward_hook(module, inputs, output):
        activations["features"] = output

    handle = target_layer.register_forward_hook(forward_hook)

    try:
        input_tensor = input_tensor.detach().clone().requires_grad_(True)

        # Forward pass with gradients enabled
        with torch.enable_grad():
            logits = model(input_tensor)

            if target_class is None:
                target_class = int(logits.argmax(dim=1).item())

            score = logits[:, target_class].sum()

            features = activations["features"]

            gradients = torch.autograd.grad(
                outputs=score,
                inputs=features,
                retain_graph=False
            )[0]

            # Global average pooling of gradients
            weights = gradients.mean(dim=(2, 3), keepdim=True)

            # Weighted combination of feature maps
            cam = (weights * features).sum(dim=1, keepdim=True)

            cam = F.relu(cam)

            cam = F.interpolate(
                cam,
                size=original_image.size[::-1],
                mode="bilinear",
                align_corners=False
            )

            cam = cam[0, 0].detach().cpu().numpy()

            if cam.max() > cam.min():
                cam = (cam - cam.min()) / (cam.max() - cam.min())
            else:
                cam = np.zeros_like(cam)

        # Generate heatmap
        import matplotlib.cm as cm

        heatmap = cm.jet(cam)[:, :, :3]
        heatmap = (heatmap * 255).astype(np.uint8)

        heatmap_image = Image.fromarray(heatmap)

        original = original_image.convert("RGB")

        overlay = Image.blend(
            original,
            heatmap_image,
            alpha=0.40
        )

        probabilities = torch.softmax(logits, dim=1)

        confidence = float(
            probabilities[0, target_class].detach().cpu()
        )

        return {
            "overlay": overlay,
            "heatmap": heatmap_image,
            "cam": cam,
            "class_index": target_class,
            "confidence": confidence,
            "probabilities": probabilities.detach().cpu().numpy()[0]
        }

    finally:
        handle.remove()
