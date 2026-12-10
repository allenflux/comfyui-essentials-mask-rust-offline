# Essentials Mask Tools (Rust Offline)

This package adapts the two **Mask Blur** and **Mask Flip** nodes by Matteo Spinelli from the upstream [ComfyUI Essentials repository](https://github.com/cubiq/ComfyUI_essentials) and keeps the original MIT copyright notice in LICENSE. It is a subset of [official Registry release 1.1.0](https://registry.comfy.org/nodes/comfyui_essentials), preserving the workflow IDs `MaskBlur+` and `MaskFlip+`. Load the subset in place of the original Essentials package to avoid duplicate IDs.

- Official archive SHA-256 `ebd99d7463c7be7f13cf8ddd064d6e9bda151199c267b0b9cb27ff634ccb6840`.
- [Upstream mask.py commit](https://github.com/cubiq/ComfyUI_essentials/blob/1f8f5ced9c29bcfcdb8742e69bde971badbe6b08/mask.py) is byte-identical to the file in the official archive, SHA-256 `93af2297598db439249dd6deb4a8f7a90625ad08b70842172c54fd074c440e4c`.
- `__init__.py` registers classes and describes their inputs. Functions lazy-import the bridge and its host PyTorch, and `ctypes` loads `_mask_ops.so` only during the first nonempty computation. Setting blur amount to zero returns the input unchanged.
- Both kernels run on the CPU. Node-facing mask shape, dtype and output placement are preserved for ordinary masks. `Mask Blur` still returns the input device in `auto` mode and ComfyUI's intermediate device in `cpu` or `gpu` mode; `gpu` does not cause this build to run a CUDA kernel. It uses two separable Gaussian passes with Torchvision's reflection boundaries and default sigma. Lower precision floats are computed in float32 and converted to the original dtype. Native flip copies raw mask elements, preserving exact bits.
- CPU memory estimates cover packing, transfer staging, output, cast and scratch before allocation. If a host-device result needs a GPU transfer, it checks the destination budget before starting. The native library borrows caller-owned disjoint buffers, checks sizes and pointer ranges, and returns a numeric error code. The only internal scratch outside the supplied workspace is a fixed-size Gaussian kernel on the stack.

## Build

Run `sh native/build.sh _mask_ops.so` on Linux x86_64 with rustc 1.85.1 and a compatible GNU system toolchain. The distributed build was compiled in `rust:1.85.1-slim-bookworm` at digest `sha256:9f841bbe9e7d8e37ceb96ed907265a3a0df7f44e3737d0b100e7907a679acb36`.
`readelf` reports ELF64 x86-64, highest required symbol version GLIBC_2.34 and dynamic dependencies on libgcc_s.so.1, libm.so.6, libc.so.6 and ld-linux-x86-64.so.2. The bridge uses C ABI version 1 with no direct dependency on CPython, Torch or CUDA symbols. The library SHA-256 is `dbd5d44f5d360a8da2028535ef2ce010bdb47cd84ffd4d47bc657dca44ef2f1d`.

Build the ZIP with `scripts/node_pack.py build`. The Registry manifest declares no Python package dependencies. Installation does not compile the library.
