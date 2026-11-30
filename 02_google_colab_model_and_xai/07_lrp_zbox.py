
"""
Layer-wise Relevance Propagation with ZBox for VGG16.

Adapted from the lecturer's 05_lrp.py starter code.

Original LRP tutorial:
https://git.tu-berlin.de/gmontavon/lrp-tutorial
"""

import copy
import torch
import torch.nn as nn
import torch.nn.functional as F


def new_layer(layer, rho):
    """Clone a layer and transform its parameters."""

    cloned = copy.deepcopy(layer)

    with torch.no_grad():

        if getattr(cloned, "weight", None) is not None:
            cloned.weight.copy_(rho(cloned.weight))

        if getattr(cloned, "bias", None) is not None:
            cloned.bias.copy_(rho(cloned.bias))

    cloned.requires_grad_(False)

    return cloned


def dense_to_conv(layers):
    """Convert VGG16 dense layers into convolutions."""

    converted_layers = []

    for idx, layer in enumerate(layers):

        if isinstance(layer, nn.Linear):

            if idx == 0:

                conv = nn.Conv2d(
                    512,
                    layer.out_features,
                    kernel_size=7
                )

            else:

                conv = nn.Conv2d(
                    layer.in_features,
                    layer.out_features,
                    kernel_size=1
                )

            conv = conv.to(
                device=layer.weight.device,
                dtype=layer.weight.dtype
            )

            with torch.no_grad():

                conv.weight.copy_(
                    layer.weight.reshape_as(conv.weight)
                )

                conv.bias.copy_(layer.bias)

            conv.requires_grad_(False)

            converted_layers.append(conv)

        else:

            converted_layers.append(layer)

    return converted_layers


def stabilise(z, epsilon=1e-9):
    """Prevent unstable division by near-zero values."""

    sign = torch.where(
        z >= 0,
        torch.ones_like(z),
        -torch.ones_like(z)
    )

    return z + epsilon * sign



def propagate_zbox(layer, activation, relevance):
    """Propagate relevance using bounded input values."""

    x = activation.detach().requires_grad_(True)

    mean = x.new_tensor(
        [0.485, 0.456, 0.406]
    ).view(1, 3, 1, 1)

    std = x.new_tensor(
        [0.229, 0.224, 0.225]
    ).view(1, 3, 1, 1)

    lower = ((0.0 - mean) / std).expand_as(x)
    upper = ((1.0 - mean) / std).expand_as(x)

    assert torch.all(x >= lower - 1e-5)
    assert torch.all(x <= upper + 1e-5)

    lower = lower.clone().detach().requires_grad_(True)
    upper = upper.clone().detach().requires_grad_(True)

    weight = layer.weight.detach()

    positive_weight = weight.clamp(min=0)
    negative_weight = weight.clamp(max=0)

    def conv(value, kernel):

        return F.conv2d(
            value,
            kernel,
            bias=None,
            stride=layer.stride,
            padding=layer.padding,
            dilation=layer.dilation,
            groups=layer.groups
        )

    z = (
        conv(x, weight)
        - conv(lower, positive_weight)
        - conv(upper, negative_weight)
    )

    z = stabilise(z, epsilon=1e-9)

    s = (relevance / z).detach()

    cx, cl, ch = torch.autograd.grad(
        outputs=(z * s).sum(),
        inputs=(x, lower, upper)
    )

    input_relevance = (
        x * cx
        + lower * cl
        + upper * ch
    ).detach()

    assert torch.isfinite(input_relevance).all()

    return input_relevance


def apply_lrp_on_vgg16(
    model,
    image,
    target_class=None
):
    """Generate input-level relevance for a target class."""

    model.eval()

    device = next(model.parameters()).device

    if image.ndim == 3:
        image = image.unsqueeze(0)

    image = image.to(device)

    assert image.ndim == 4
    assert image.shape[0] == 1

    # =====================================
    # STEP 1: EXTRACT VGG16 LAYERS
    # =====================================

    vgg = model.vgg16

    layers = (
        list(vgg.features)
        + [vgg.avgpool]
        + dense_to_conv(list(vgg.classifier))
    )

    n_layers = len(layers)

    # =====================================
    # STEP 2: STORE FORWARD ACTIVATIONS
    # =====================================

    activations = [image.detach().clone()]

    with torch.no_grad():

        for layer in layers:

            activation = layer(
                activations[-1].clone()
            )

            activations.append(
                activation.detach()
            )

        logits = activations[-1].reshape(1, -1)

        original_logits = model(image)

        # Verify dense-to-convolution equivalence
        torch.testing.assert_close(
            logits,
            original_logits,
            rtol=1e-4,
            atol=1e-4
        )

    # =====================================
    # STEP 3: INITIALISE TARGET RELEVANCE
    # =====================================

    predicted_class = int(
        logits.argmax(dim=1).item()
    )

    if target_class is None:
        target_class = predicted_class

    target_class = int(target_class)

    assert 0 <= target_class < logits.shape[1]

    relevance = torch.zeros_like(
        activations[-1]
    )

    relevance[:, target_class] = (
        activations[-1][:, target_class]
    )

    initial_relevance = relevance.sum().item()

    # =====================================
    # STEP 4: PROPAGATE RELEVANCE BACKWARD
    # =====================================

    with torch.enable_grad():

        for idx in reversed(range(n_layers)):

            current = layers[idx]

            if idx == 0:

                assert isinstance(current, nn.Conv2d)

                relevance = propagate_zbox(
                    current,
                    activations[idx],
                    relevance
                )

                continue

            # Replace max pooling with average pooling
            if isinstance(current, nn.MaxPool2d):

                current = nn.AvgPool2d(
                    kernel_size=current.kernel_size,
                    stride=current.stride,
                    padding=current.padding
                )

            supported_layers = (
                nn.Conv2d,
                nn.Linear,
                nn.AvgPool2d,
                nn.AdaptiveAvgPool2d
            )

            if isinstance(current, supported_layers):

                a = (
                    activations[idx]
                    .detach()
                    .requires_grad_(True)
                )

                # Lower layers: LRP-Gamma
                if idx <= 16:

                    rho = lambda p: (
                        p + 0.25 * p.clamp(min=0)
                    )

                    epsilon = 1e-9

                # Middle layers: LRP-Epsilon
                elif idx <= 30:

                    rho = lambda p: p
                    epsilon = None

                # Upper layers: LRP-0
                else:

                    rho = lambda p: p
                    epsilon = 1e-9

                transformed_layer = new_layer(
                    current,
                    rho
                )

                z = transformed_layer(a)

                if epsilon is None:

                    epsilon = (
                        1e-9
                        + 0.25
                        * z.detach().square().mean().sqrt()
                    )

                z = stabilise(z, epsilon)

                s = (relevance / z).detach()

                c = torch.autograd.grad(
                    outputs=(z * s).sum(),
                    inputs=a
                )[0]

                relevance = (a * c).detach()

                del a, z, s, c, transformed_layer

            # ReLU and evaluation-mode dropout
            else:

                assert relevance.shape == (
                    activations[idx].shape
                )

    # =====================================
    # STEP 5: VERIFY RELEVANCE OUTPUT
    # =====================================

    assert relevance.shape == image.shape
    assert torch.isfinite(relevance).all()

    # Aggregate relevance across RGB channels
    relevance_map = relevance.sum(dim=1)[0]

    return {
        "relevance": relevance.cpu(),
        "relevance_map": relevance_map.cpu(),
        "predicted_class": predicted_class,
        "target_class": target_class,
        "initial_relevance": initial_relevance,
        "input_relevance_sum": relevance.sum().item()
    }
