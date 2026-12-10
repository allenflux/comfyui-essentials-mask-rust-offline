"""Bridge ComfyUI tensors to the CPU-only, allocation-free Rust kernels."""

import ctypes
from functools import lru_cache
from pathlib import Path
import platform

import torch

from comfy import model_management

from ._offline_memory import check_allocation


@lru_cache(maxsize=1)
def _library():
    system, machine = platform.system(), platform.machine()
    if system != "Linux" or machine not in {"x86_64", "AMD64"}:
        raise RuntimeError(
            f"Essentials Mask Tools needs its Linux x86_64 Rust library; this host is {system}/{machine}."
        )

    location = Path(__file__).with_name("_mask_ops.so")
    try:
        lib = ctypes.CDLL(str(location))
    except OSError as error:
        raise RuntimeError(f"Cannot load Essentials Mask Tools Rust library {location}: {error}") from error

    pointer, size = ctypes.c_void_p, ctypes.c_size_t
    lib.mask_ops_abi_version.argtypes = []
    lib.mask_ops_abi_version.restype = ctypes.c_uint32
    if lib.mask_ops_abi_version() != 1:
        raise RuntimeError("Essentials Mask Tools Rust library ABI must be version 1.")

    lib.mask_flip.argtypes = [pointer, size, pointer, size, size, size, size, size, ctypes.c_uint32]
    lib.mask_flip.restype = ctypes.c_int32
    for function in (lib.mask_blur_f32, lib.mask_blur_f64):
        function.argtypes = [pointer, size, pointer, size, pointer, size, size, size, size, size]
        function.restype = ctypes.c_int32
    return lib


def _batched(mask):
    if mask.ndim not in (2, 3) or mask.layout != torch.strided:
        raise ValueError("Essentials Mask Tools expects a dense mask of shape [height, width] or [batch, height, width].")
    return mask.unsqueeze(0) if mask.ndim == 2 else mask


def _finish(output, device):
    return output if output.device == device else output.to(device)


def _preflight(mask, target, op, host_bytes):
    source_bytes = mask.numel() * mask.element_size()
    check_allocation(host_bytes, "cpu", op)
    if mask.device.type != "cpu" and not mask.is_contiguous():
        check_allocation(source_bytes, mask.device, f"{op} input packing")
    if target.type != "cpu":
        check_allocation(source_bytes, target, f"{op} output transfer")


def _to_cpu(mask):
    return mask.detach().to(device="cpu", memory_format=torch.contiguous_format).contiguous()


def _check_status(status, name):
    if status:
        raise RuntimeError(f"{name} Rust kernel failed with status {status}.")


def flip(mask, axis):
    mask = _batched(mask)
    flags = {"x": 1, "y": 2, "xy": 3}.get(axis)
    if flags is None:
        raise ValueError(f"Unsupported mask flip axis {axis!r}.")

    item_bytes = mask.element_size()
    byte_count = mask.numel() * item_bytes
    copies = 1 + (mask.device.type != "cpu") + (not mask.is_contiguous())
    _preflight(mask, mask.device, "Rust Mask Flip host buffers", copies * byte_count)
    if not byte_count:
        return mask.clone()

    source = _to_cpu(mask)
    output = torch.empty_like(source)
    _check_status(
        _library().mask_flip(
            source.data_ptr(), byte_count, output.data_ptr(), byte_count, *mask.shape, item_bytes, flags
        ),
        "Mask Flip",
    )
    return _finish(output, mask.device)


def blur(mask, amount, device):
    mask = _batched(mask)
    if not 1 <= amount <= 256:
        raise ValueError(f"Mask Blur amount {amount} is outside the supported range 1 to 256.")
    if device not in {"auto", "cpu", "gpu"}:
        raise ValueError(f"Unsupported mask blur device {device!r}.")
    if mask.is_complex():
        raise ValueError("Mask Blur requires a real-valued mask.")

    kernel_size = amount + (amount % 2 == 0)
    target = mask.device if device == "auto" else torch.device(model_management.intermediate_device())
    count = mask.numel()
    if not count:
        return _finish(mask, target)
    if kernel_size // 2 >= min(mask.shape[-2:]):
        raise ValueError("Mask Blur reflection radius must be smaller than both mask dimensions.")

    work_dtype = torch.float64 if mask.dtype == torch.float64 else torch.float32
    is_cast = mask.dtype != work_dtype
    source_bytes = count * mask.element_size()
    work_bytes = count * (8 if work_dtype == torch.float64 else 4)
    host_copies = (mask.device.type != "cpu") + (not mask.is_contiguous())
    host_bytes = (2 + is_cast) * work_bytes + (host_copies + is_cast) * source_bytes
    _preflight(mask, target, "Rust Mask Blur host buffers", host_bytes)

    source = _to_cpu(mask).to(work_dtype)
    scratch = torch.empty_like(source)
    output = torch.empty_like(source)
    lib = _library()
    function = lib.mask_blur_f64 if work_dtype == torch.float64 else lib.mask_blur_f32
    _check_status(
        function(
            source.data_ptr(), count, scratch.data_ptr(), count, output.data_ptr(), count,
            *mask.shape, kernel_size,
        ),
        "Mask Blur",
    )
    if not mask.is_floating_point():
        output.round_()
    return _finish(output.to(mask.dtype), target)
