"""Original library CAM algorithms with observation of their unprocessed maps."""
import hashlib

import numpy as np
import torch
from torch import nn
from pytorch_grad_cam import GradCAM, HiResCAM
from pytorch_grad_cam.utils.model_targets import ClassifierOutputTarget

from .metrics import gradient_compensation, compensation_summary, map_difference


class ClassificationAdapter(nn.Module):
    """Expose logits for a fixed anatomical plane; keep the original forward."""
    def __init__(self, model, plane_index):
        super().__init__()
        self.model = model
        self.plane_index = plane_index

    def forward(self, images):
        planes = torch.full((images.shape[0],), self.plane_index,
                            dtype=torch.long, device=images.device)
        logits, _ = self.model(images, planes)
        return logits


class _RecordRawMap:
    def get_cam_image(self, input_tensor, target_layer, targets, activations,
                      grads, eigen_smooth=False):
        # Delegate the entire algorithm to the library. Observe its return
        # before BaseCAM applies ReLU, resizing, and normalization.
        raw = super().get_cam_image(input_tensor, target_layer, targets,
                                    activations, grads, eigen_smooth)
        self.recorded = {
            'raw': np.asarray(raw).copy(),
            'gradients': np.asarray(grads).copy(),
            'activation_shape': list(activations.shape),
        }
        return raw


class RecordedGradCAM(_RecordRawMap, GradCAM):
    pass


class RecordedHiResCAM(_RecordRawMap, HiResCAM):
    pass


def state_fingerprint(model):
    """Include parameters and buffers, such as BatchNorm running statistics."""
    digest = hashlib.sha256()
    for name, value in model.state_dict().items():
        tensor = value.detach().cpu().contiguous()
        digest.update(name.encode())
        digest.update(str((tensor.dtype, tuple(tensor.shape))).encode())
        digest.update(tensor.numpy().tobytes())
    return digest.hexdigest()


def compare(model, images, plane_index=0, target=None, layers=('enc3', 'enc4')):
    """Compare one preprocessed image on each layer independently.

    No optimizer, augmentation smoothing, or eigen smoothing. Restore original
    module modes and pre-existing parameter gradients, even on failure.
    Returns JSON-compatible diagnostics plus NumPy arrays for numerical review.
    """
    if torch.is_inference_mode_enabled():
        raise ValueError('CAM requires autograd; call outside torch.inference_mode().')
    if images.ndim != 4 or images.shape[:2] != (1, 3) or not torch.isfinite(images).all():
        raise ValueError('Expected one finite image with shape [1, 3, H, W].')
    if plane_index not in (0, 1, 2):
        raise ValueError('Plane index must be 0, 1, or 2.')
    layers = tuple(layers)
    if not layers or len(set(layers)) != len(layers) or any(k not in ('enc3', 'enc4') for k in layers):
        raise ValueError('Select enc3 and/or enc4 once each.')
    device = next(model.parameters()).device
    x = images.detach().clone().to(device).requires_grad_(True)
    modes = [(module, module.training) for module in model.modules()]
    saved_gradients = [(parameter, parameter.grad) for parameter in model.parameters()]
    before_hash = state_fingerprint(model)
    arrays, records = {}, {}
    try:
        model.eval()
        plane = torch.tensor([plane_index], device=device)
        with torch.no_grad():
            before_cls, before_seg = model(x, plane)
        selected = int(before_cls.argmax(1).item()) if target is None else target
        if not isinstance(selected, int) or not 0 <= selected < before_cls.shape[1]:
            raise ValueError('Target must be a valid integer class index.')
        adapter = ClassificationAdapter(model, plane_index)
        adapter.eval()
        targets = [ClassifierOutputTarget(selected)]
        for layer in layers:
            methods = {}
            for name, algorithm in [('gradcam', RecordedGradCAM), ('hirescam', RecordedHiResCAM)]:
                cam = algorithm(model=adapter, target_layers=[getattr(model, layer)])
                try:
                    with torch.enable_grad():
                        normalized = cam(input_tensor=x, targets=targets,
                                         aug_smooth=False, eigen_smooth=False)
                    methods[name] = {**cam.recorded, 'normalized': normalized.copy()}
                    if not torch.equal(cam.outputs.detach(), before_cls):
                        raise RuntimeError('Classification logits changed during CAM computation.')
                finally:
                    cam.activations_and_grads.release()
            gc, hr = methods['gradcam'], methods['hirescam']
            gradients_match = np.array_equal(gc['gradients'], hr['gradients'])
            if not gradients_match:
                raise RuntimeError('The two methods did not receive identical gradients.')
            stats = gradient_compensation(gc['gradients'])
            records[layer] = {
                'activation_shape': gc['activation_shape'],
                'gradient_shape': list(gc['gradients'].shape),
                'gradients_identical': gradients_match,
                'raw_difference': map_difference(gc['raw'], hr['raw']),
                'normalized_difference': map_difference(gc['normalized'], hr['normalized']),
                'compensation': compensation_summary(gc['gradients'], stats),
                'maps': {
                    name: {
                        'raw_min': float(values['raw'].min()),
                        'raw_max': float(values['raw'].max()),
                        'zero_after_relu': bool(not np.any(values['raw'] > 0)),
                    } for name, values in methods.items()
                },
            }
            for name, values in methods.items():
                for kind in ('raw', 'normalized'):
                    arrays[f'{layer}_{name}_{kind}'] = values[kind]
            arrays[f'{layer}_gradients'] = gc['gradients']
            for name, values in stats.items():
                arrays[f'{layer}_{name}'] = values
        with torch.no_grad():
            after_cls, after_seg = model(x, plane)
        after_hash = state_fingerprint(model)
        unchanged = {
            'classification_logits_identical': torch.equal(before_cls, after_cls),
            'segmentation_logits_identical': torch.equal(before_seg, after_seg),
            'weights_and_buffers_identical': before_hash == after_hash,
        }
        if not all(unchanged.values()):
            raise RuntimeError(f'Model preservation check failed: {unchanged}')
        arrays['classification_logits'] = before_cls.cpu().numpy()
        arrays['segmentation_logits'] = before_seg.cpu().numpy()
        return {
            'target_index': selected, 'plane_index': plane_index,
            'input_shape': list(x.shape), 'layers': records,
            'state_sha256_before': before_hash, 'state_sha256_after': after_hash,
            'preservation': unchanged,
        }, arrays
    finally:
        for parameter, gradient in saved_gradients:
            parameter.grad = gradient
        for module, training in modes:
            module.training = training
