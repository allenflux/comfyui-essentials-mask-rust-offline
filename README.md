# Essentials Mask Tools (Rust Offline)

Two mask nodes from [ComfyUI Essentials](https://github.com/cubiq/ComfyUI_essentials), implemented with a precompiled Rust shared library.

| Node | Workflow ID | Behavior |
| --- | --- | --- |
| Mask Flip | `MaskFlip+` | Flip a mask horizontally, vertically, or across both axes. |
| Mask Blur | `MaskBlur+` | Apply Gaussian blur with reflected edges. A zero blur amount returns the input unchanged. |

The nodes preserve the upstream input schema. Mask Blur retains the original device-placement modes for its output.

## Linux installation

The prebuilt package targets **Linux x86-64**. It was verified on Ubuntu 24.04 using `nvidia/cuda:13.0.2-base-ubuntu24.04`, Python 3.12, and CPU PyTorch 2.14.1. The native kernels run on the CPU. PyTorch comes from the ComfyUI environment.

Use a ComfyUI build that provides `comfy.memory_management.check_cpu_allocation`. The library is bundled in the ZIP and loads when a workflow runs the node. Installation works offline with the host dependencies already installed.

1. Download `comfyui-essentials-mask-rust-offline-1.1.0.zip` and its `.sha256` file from the [versioned ZIP directory](https://github.com/allenflux/comfyui-essentials-mask-rust-offline/tree/linux-amd64-v1.1.0/dist). From the download directory, run `sha256sum -c comfyui-essentials-mask-rust-offline-1.1.0.zip.sha256`.
2. From the ComfyUI root, extract the ZIP so that `__init__.py` is directly inside the node folder.

   ```sh
   mkdir -p custom_nodes/comfyui-essentials-mask-rust-offline
   unzip /path/to/comfyui-essentials-mask-rust-offline-1.1.0.zip -d custom_nodes/comfyui-essentials-mask-rust-offline
   ```

3. Restart ComfyUI. Use a single provider for the listed workflow IDs if the upstream pack is also installed.

## Build the shared library

From the repository root on Linux x86-64, run `sh native/build.sh _mask_ops.so` with Rust 1.85.1 and a GNU toolchain.

See [PACKAGING.md](PACKAGING.md) for the upstream revision, toolchain and ABI details. The code is distributed under the [MIT license](LICENSE).
