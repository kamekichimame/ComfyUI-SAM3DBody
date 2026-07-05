# Copyright (c) Meta Platforms, Inc. and affiliates.
import logging
import torch

from .model import SAM3DBody
from .model_dinov3 import LinearKMaskedBias, RopePositionEmbedding
from .configs import get_default_config

log = logging.getLogger("sam3dbody")


def load_sam_3d_body(checkpoint_path: str = "", device: str = None, mhr_path: str = "", dtype: torch.dtype = None):

    import comfy.model_management

    if device is None:
        device = str(comfy.model_management.get_torch_device())

    model_cfg = get_default_config()

    # Configure model
    model_cfg.defrost()
    model_cfg.MODEL.MHR_HEAD.MHR_MODEL_PATH = mhr_path
    model_cfg.freeze()

    # Load safetensors checkpoint to CPU
    from safetensors.torch import load_file
    state_dict = load_file(str(checkpoint_path), device="cpu")

    # Build model on meta device (zero memory, no random init)
    with torch.device("meta"):
        model = SAM3DBody(model_cfg)

    # Load checkpoint weights — assign=True replaces meta tensors with real data
    model.load_state_dict(state_dict, strict=False, assign=True)

    # Materialize any remaining meta tensors (params/buffers not in checkpoint)
    for name, param in list(model.named_parameters()):
        if param.device.type == 'meta':
            parts = name.split('.')
            mod = model
            for p in parts[:-1]:
                mod = getattr(mod, p)
            mod._parameters[parts[-1]] = torch.nn.Parameter(
                torch.zeros(param.shape, dtype=param.dtype, device='cpu'),
                requires_grad=param.requires_grad,
            )
    for name, buf in list(model.named_buffers()):
        if buf.device.type == 'meta':
            parts = name.split('.')
            mod = model
            for p in parts[:-1]:
                mod = getattr(mod, p)
            mod._buffers[parts[-1]] = torch.zeros(buf.shape, dtype=buf.dtype, device='cpu')

    for module in model.modules():
        if isinstance(module, LinearKMaskedBias):
            module._init_bias_mask()
        if isinstance(module, RopePositionEmbedding):
            module._init_weights()

    # Fix C: Re-initialize persistent=False buffers with correct dtype
    load_device = comfy.model_management.get_torch_device()
    model.image_mean = torch.tensor(model_cfg.MODEL.IMAGE_MEAN, dtype=dtype, device=load_device).view(-1, 1, 1)
    model.image_std = torch.tensor(model_cfg.MODEL.IMAGE_STD, dtype=dtype, device=load_device).view(-1, 1, 1)

    # Cast model weights to target dtype, then restore MHR JIT models to fp32
    # (sparse CUDA ops in MHR don't support bf16)
    if dtype is not None:
        model.to(dtype=dtype)
        model.head_pose.mhr.float()
        model.head_pose_hand.mhr.float()

    # Move MHR model to load_device.
    # MHR is constructed on CPU ("ModelPatcher handles device placement" assumption
    # turned out to be false — ComfyUI's ModelPatcher does not move pymomentum/JIT
    # submodules). MHR.from_files() returns an nn.Module whose Character/BlendShape
    # wrap self.shape_vectors / self.base_shape buffers; these buffers hold BMM weight
    # matrices that must be on the same device as runtime input.
    model.head_pose.mhr.to(device=load_device)
    model.head_pose_hand.mhr.to(device=load_device)

    log.info(f" image_mean: {model.image_mean.flatten().tolist()}")
    log.info(f" image_std: {model.image_std.flatten().tolist()}")

    model.eval()
    return model, model_cfg, mhr_path
