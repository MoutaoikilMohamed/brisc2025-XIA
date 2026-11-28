"""Synthetic checks validate the prototype, not medical explanation quality."""
import numpy as np
import pytest
import torch
from torch import nn

pytest.importorskip('pytorch_grad_cam', reason='Install the optional .[xai] dependencies.')

from pytorch_grad_cam import GradCAM, HiResCAM
from pytorch_grad_cam.utils.model_targets import ClassifierOutputTarget

from brisc_mri.model import PlaneConditionedMultiTaskUNet
from brisc_mri.xai.cams import (
    ClassificationAdapter, RecordedGradCAM, RecordedHiResCAM, compare,
    state_fingerprint,
)
from brisc_mri.xai.metrics import gradient_compensation, map_difference

torch.set_num_threads(2)


def test_signed_compensation_and_inactive_channels():
    gradients = np.array([[[[2, 1], [-2, -1]], [[1, 2], [3, 4]],
                           [[-1, -2], [-3, -4]], [[0, 0], [0, 0]]]])
    result = gradient_compensation(gradients)
    np.testing.assert_array_equal(result['P'], [[3, 10, 0, 0]])
    np.testing.assert_array_equal(result['N'], [[3, 0, 10, 0]])
    np.testing.assert_array_equal(result['C'][0, :3], [1, 0, 0])
    assert np.isnan(result['C'][0, 3]) and not result['active'][0, 3]
    with pytest.raises(ValueError, match='BCHW'):
        gradient_compensation(np.zeros((3, 3)))
    with pytest.raises(ValueError, match='finite'):
        gradient_compensation(np.full((1, 1, 2, 2), np.nan))
    assert map_difference(np.zeros((2, 2)), np.zeros((2, 2)))['allclose']


class SignedToy(nn.Module):
    """One feature map with deliberately opposing spatial gradients."""
    def __init__(self):
        super().__init__()
        self.features = nn.Conv2d(1, 1, 1, bias=False)
        self.head = nn.Linear(4, 2, bias=False)
        with torch.no_grad():
            self.features.weight.fill_(1)
            self.head.weight.copy_(torch.tensor([[2., 1., -2., -1.], [0., 0., 0., 0.]]))

    def forward(self, x):
        return self.head(self.features(x).flatten(1))


@pytest.mark.parametrize('original,instrumented', [
    (GradCAM, RecordedGradCAM), (HiResCAM, RecordedHiResCAM),
])
def test_recording_does_not_change_library_algorithm(original, instrumented):
    model = SignedToy().eval()
    image = torch.tensor([[[[1., 2.], [3., 4.]]]])
    target = [ClassifierOutputTarget(0)]
    cam = original(model, [model.features])
    try:
        expected = cam(image, targets=target)
    finally:
        cam.activations_and_grads.release()
    recorded = instrumented(model, [model.features])
    try:
        actual = recorded(image, targets=target)
        np.testing.assert_array_equal(actual, expected)
        stats = gradient_compensation(recorded.recorded['gradients'])
        assert stats['C'][0, 0] == 1
        if original is GradCAM:
            np.testing.assert_array_equal(recorded.recorded['raw'], np.zeros((1, 2, 2)))
        else:
            np.testing.assert_array_equal(recorded.recorded['raw'], [[[2, 2], [-6, -4]]])
    finally:
        recorded.activations_and_grads.release()
    assert not model.features._forward_hooks


def test_brisc_dimensions_equivalence_and_preservation():
    torch.manual_seed(7)
    model = PlaneConditionedMultiTaskUNet(pretrained=False).eval()
    image = torch.randn(1, 3, 256, 256)
    # Check all three planes, both explicit and automatically selected targets.
    before = state_fingerprint(model)
    with torch.no_grad():
        baseline_cls, baseline_seg = model(image, torch.tensor([0]))
        adapter_cls = ClassificationAdapter(model, 0)(image)
    assert torch.equal(baseline_cls, adapter_cls)
    # Existing gradients, requires_grad flags, and mode must also survive CAM.
    first = next(model.parameters())
    first.grad = torch.ones_like(first)
    previous_gradient = first.grad
    flags = [p.requires_grad for p in model.parameters()]
    for plane in (0, 1, 2):
        report, arrays = compare(model, image, plane_index=plane, target=1 if plane else None)
        assert report['layers']['enc3']['activation_shape'] == [1, 256, 16, 16]
        assert report['layers']['enc4']['activation_shape'] == [1, 512, 8, 8]
        assert report['layers']['enc4']['raw_difference']['allclose']
        assert report['layers']['enc4']['normalized_difference']['allclose']
        assert report['layers']['enc4']['compensation']['mixed_sign_channels'] == 0
        assert report['layers']['enc4']['compensation']['mean_C_active'] == 0
        assert all(report['preservation'].values())
        assert arrays['enc3_gradients'].shape == (1, 256, 16, 16)
        for layer in ('enc3', 'enc4'):
            assert np.isfinite(arrays[f'{layer}_gradcam_normalized']).all()
            assert report['layers'][layer]['gradients_identical']
            assert not getattr(model, layer)._forward_hooks
    with torch.no_grad():
        after_cls, after_seg = model(image, torch.tensor([0]))
    assert torch.equal(baseline_cls, after_cls) and torch.equal(baseline_seg, after_seg)
    assert before == state_fingerprint(model)
    assert first.grad is previous_gradient
    assert torch.all(first.grad == 1)
    assert [p.requires_grad for p in model.parameters()] == flags
    assert not any(m.training for m in model.modules())


def test_cleanup_on_exception_and_frozen_weights():
    model = PlaneConditionedMultiTaskUNet(pretrained=False)
    # Exercise restoration of mixed module modes and disabled parameter grads.
    model.enc3.eval()
    modes = [m.training for m in model.modules()]
    for p in model.parameters():
        p.requires_grad_(False)
    with pytest.raises(ValueError, match='Target'):
        compare(model, torch.zeros(1, 3, 64, 64), target=99)
    assert [m.training for m in model.modules()] == modes
    report, _ = compare(model, torch.randn(1, 3, 64, 64), layers=('enc4',))
    assert all(report['preservation'].values())
    assert [m.training for m in model.modules()] == modes
    assert not any(p.requires_grad for p in model.parameters())
    assert not model.enc4._forward_hooks


def test_raw_and_packaged_checkpoint_loading(tmp_path):
    import joblib
    from brisc_mri.data import CLASS_NAMES, PLANE_CODES, MEAN, STD
    from brisc_mri.xai.loading import load_model
    model = PlaneConditionedMultiTaskUNet(pretrained=False).eval()
    expected = state_fingerprint(model)
    path = tmp_path / 'model.pt'
    for payload in [model.state_dict(), {'model_state_dict': model.state_dict(),
                                        'class_names': CLASS_NAMES, 'plane_codes': PLANE_CODES}]:
        torch.save(payload, path)
        assert state_fingerprint(load_model(path)) == expected
    bundle = {'state_dict': model.state_dict(), 'classes': CLASS_NAMES,
              'planes': ('axial', 'coronal', 'sagittal'), 'img_size': 256,
              'norm_mean': MEAN, 'norm_std': STD}
    path = tmp_path / 'model.joblib'
    joblib.dump(bundle, path)
    assert state_fingerprint(load_model(path)) == expected
    bundle['classes'] = list(reversed(CLASS_NAMES))
    joblib.dump(bundle, path)
    with pytest.raises(ValueError, match='class order'):
        load_model(path)


def test_hooks_and_modes_restored_if_library_call_fails(monkeypatch):
    model = PlaneConditionedMultiTaskUNet(pretrained=False)
    modes = [m.training for m in model.modules()]
    fingerprint = state_fingerprint(model)

    def fail(*args, **kwargs):
        raise RuntimeError('Injected CAM failure')

    monkeypatch.setattr(RecordedHiResCAM, 'get_cam_image', fail)
    with pytest.raises(RuntimeError, match='Injected CAM failure'):
        compare(model, torch.zeros(1, 3, 64, 64), layers=('enc3',))
    assert not model.enc3._forward_hooks
    assert [m.training for m in model.modules()] == modes
    assert state_fingerprint(model) == fingerprint
    assert all(p.grad is None for p in model.parameters())
