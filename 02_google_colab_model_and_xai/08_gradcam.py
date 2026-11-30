
import torch
import torch.nn as nn
import torch.nn.functional as F


def generate_gradcam(
    model,
    input_tensor,
    target_class=None,
    target_layer=None
):
    """
    Generate a class-specific Grad-CAM heatmap
    for a single input image.
    """

    model.eval()

    device = next(model.parameters()).device

    # Prepare input tensor
    if input_tensor.ndim == 3:
        input_tensor = input_tensor.unsqueeze(0)

    if input_tensor.ndim != 4 or input_tensor.shape[0] != 1:
        raise ValueError("A single input image is required.")

    input_tensor = (
        input_tensor.detach()
        .clone()
        .to(device)
        .requires_grad_(True)
    )

    # Automatically identify final convolutional layer
    if target_layer is None:

        conv_layers = [
            layer
            for layer in model.modules()
            if isinstance(layer, nn.Conv2d)
        ]

        if not conv_layers:
            raise ValueError("No convolutional layers found.")

        target_layer = conv_layers[-1]

    captured = {}

    def forward_hook(module, inputs, output):

        # Preserve pre-ReLU feature maps
        captured["activations"] = output.detach().clone()

        def gradient_hook(gradient):
            captured["gradients"] = gradient.detach().clone()

        output.register_hook(gradient_hook)

    hook = target_layer.register_forward_hook(
        forward_hook
    )

    model.zero_grad(set_to_none=True)

    try:

        with torch.enable_grad():

            # Forward propagation
            logits = model(input_tensor)

            probabilities = torch.softmax(
                logits.detach(),
                dim=1
            )

            predicted_class = int(
                logits.argmax(dim=1).item()
            )

            if target_class is None:
                target_class = predicted_class

            target_class = int(target_class)

            if not 0 <= target_class < logits.shape[1]:
                raise ValueError("Invalid target class.")

            # Backpropagate selected class logit
            class_score = logits[0, target_class]

            class_score.backward()

        activations = captured["activations"]
        gradients = captured["gradients"]

        # Global average pooling of gradients
        weights = gradients.mean(
            dim=(2, 3),
            keepdim=True
        )

        # Weighted combination of feature maps
        cam = (weights * activations).sum(
            dim=1,
            keepdim=True
        )

        # Retain positive class contributions
        cam = F.relu(cam)

        # Resize heatmap to input resolution
        cam = F.interpolate(
            cam,
            size=input_tensor.shape[-2:],
            mode="bilinear",
            align_corners=False
        )

        # Min-max normalisation
        cam_min = cam.min()
        cam_max = cam.max()

        if (cam_max - cam_min).item() > 1e-12:

            cam = (
                (cam - cam_min)
                / (cam_max - cam_min)
            )

        else:

            cam = torch.zeros_like(cam)

        heatmap = (
            cam.squeeze()
            .detach()
            .cpu()
            .numpy()
        )

        return {
            "heatmap": heatmap,
            "predicted_class": predicted_class,
            "target_class": target_class,
            "confidence": float(
                probabilities[0, predicted_class].item()
            ),
            "target_probability": float(
                probabilities[0, target_class].item()
            ),
            "activation_shape": tuple(activations.shape),
            "gradient_shape": tuple(gradients.shape),
            "logits": logits.detach().cpu()
        }

    finally:

        hook.remove()

        model.zero_grad(set_to_none=True)
