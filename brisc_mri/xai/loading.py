"""Load existing BRISC weights without downloading or fitting a backbone."""
from collections.abc import Mapping
import hashlib
from pathlib import Path

import joblib
import numpy as np
import torch

from ..data import CLASS_NAMES, PLANE_CODES, MEAN, STD
from ..model import PlaneConditionedMultiTaskUNet


def file_sha256(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def load_model(checkpoint, device='cpu'):
    path = Path(checkpoint).expanduser()
    if path.suffix.lower() == '.joblib':
        payload = joblib.load(path)
        if not isinstance(payload, Mapping) or 'state_dict' not in payload:
            raise ValueError('Bundle must contain state_dict.')
        if tuple(payload.get('classes', ())) != CLASS_NAMES:
            raise ValueError('Bundle class order does not match BRISC.')
        if tuple(payload.get('planes', ())) != ('axial', 'coronal', 'sagittal'):
            raise ValueError('Bundle plane order does not match BRISC.')
        if payload.get('img_size') != 256:
            raise ValueError('This prototype expects the trained 256-pixel preprocessing.')
        for key, expected in [('norm_mean', MEAN), ('norm_std', STD)]:
            actual = np.asarray(payload.get(key, []))
            if actual.shape != (3,) or not np.allclose(actual, expected):
                raise ValueError(f'Unsupported {key}: preprocessing must match training.')
        state = payload['state_dict']
    else:
        payload = torch.load(path, map_location='cpu', weights_only=True)
        if not isinstance(payload, Mapping):
            raise ValueError('Checkpoint must contain a state dictionary.')
        if 'model_state_dict' in payload:
            if tuple(payload.get('class_names', CLASS_NAMES)) != CLASS_NAMES:
                raise ValueError('Checkpoint class order does not match BRISC.')
            if tuple(payload.get('plane_codes', PLANE_CODES)) != PLANE_CODES:
                raise ValueError('Checkpoint plane order does not match BRISC.')
            state = payload['model_state_dict']
        else:
            state = payload
    model = PlaneConditionedMultiTaskUNet(pretrained=False)
    model.load_state_dict(state, strict=True)
    return model.to(device).eval()
