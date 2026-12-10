# Copyright (c) ModelScope Contributors. All rights reserved.
from .base import ALL_BASE_STRATEGY, ConfigLossScale, LossScale
from .frame import get_frame_loss_scale
from .mapping import get_loss_scale, loss_scale_map


def build_supervision(*, frame_template: bool, loss_scale: str):
    if frame_template:
        return get_frame_loss_scale(loss_scale)
    return get_loss_scale(loss_scale)
