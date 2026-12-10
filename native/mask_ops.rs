// Offline adaptation of the Mask Flip and Mask Blur nodes by Matteo Spinelli.
// SPDX-License-Identifier: MIT
#![deny(unsafe_op_in_unsafe_fn)]

use std::{mem, mem::MaybeUninit, panic, ptr, slice};

const INVALID_ARGUMENT: i32 = 1;
const PANIC: i32 = 2;
const MAX_KERNEL: usize = 257;

#[no_mangle]
pub extern "C" fn mask_ops_abi_version() -> u32 {
    1
}

fn count(batch: usize, height: usize, width: usize) -> Option<usize> {
    batch.checked_mul(height)?.checked_mul(width)
}

fn limits<T>(pointer: *const T, count: usize) -> Option<(usize, usize)> {
    let start = pointer as usize;
    if start == 0 || start % mem::align_of::<T>() != 0 {
        return None;
    }
    let length = count.checked_mul(mem::size_of::<T>())?;
    if length > isize::MAX as usize {
        return None;
    }
    Some((start, start.checked_add(length)?))
}

fn separate(left: (usize, usize), right: (usize, usize)) -> bool {
    left.1 <= right.0 || right.1 <= left.0
}

fn status(action: impl FnOnce() -> i32) -> i32 {
    panic::catch_unwind(panic::AssertUnwindSafe(action)).unwrap_or(PANIC)
}

/// Copy a contiguous BHW mask with the selected axes reversed.
///
/// # Safety
/// The caller must keep input and output alive for the call, provide exactly
/// the advertised byte counts and never modify or reuse them concurrently.
#[no_mangle]
pub unsafe extern "C" fn mask_flip(
    input: *const u8,
    input_len: usize,
    output: *mut u8,
    output_len: usize,
    batch: usize,
    height: usize,
    width: usize,
    item_bytes: usize,
    axes: u32,
) -> i32 {
    if item_bytes == 0 || !(1..=3).contains(&axes) {
        return INVALID_ARGUMENT;
    }
    let Some(bytes) = count(batch, height, width).and_then(|n| n.checked_mul(item_bytes)) else {
        return INVALID_ARGUMENT;
    };
    if bytes != input_len || bytes != output_len {
        return INVALID_ARGUMENT;
    }
    if bytes == 0 {
        return 0;
    }
    let (Some(src), Some(dst)) = (limits(input, bytes), limits(output, bytes)) else {
        return INVALID_ARGUMENT;
    };
    if !separate(src, dst) {
        return INVALID_ARGUMENT;
    }

    status(|| {
        let row_bytes = width * item_bytes;
        let plane_bytes = row_bytes * height;

        for plane in 0..batch {
            for y in 0..height {
                let from_y = if axes & 2 == 0 { y } else { height - 1 - y };
                let from = plane * plane_bytes + from_y * row_bytes;
                let to = plane * plane_bytes + y * row_bytes;

                if axes & 1 == 0 {
                    // SAFETY: Full rows are inside the disjoint validated buffers.
                    unsafe { ptr::copy_nonoverlapping(input.add(from), output.add(to), row_bytes) };
                } else {
                    for x in 0..width {
                        let pixel = from + (width - 1 - x) * item_bytes;
                        let destination = to + x * item_bytes;
                        // SAFETY: Each complete pixel is inside its validated row.
                        unsafe {
                            ptr::copy_nonoverlapping(
                                input.add(pixel),
                                output.add(destination),
                                item_bytes,
                            )
                        };
                    }
                }
            }
        }
        0
    })
}

fn reflected(position: usize, offset: isize, length: usize) -> usize {
    let index = position as isize + offset;
    if index < 0 {
        (-index) as usize
    } else if index >= length as isize {
        (2 * (length as isize - 1) - index) as usize
    } else {
        index as usize
    }
}

fn gaussian_kernel(size: usize, weights: &mut [f64; MAX_KERNEL]) {
    let radius = (size / 2) as isize;
    // Torchvision's default sigma as a function of its odd kernel width.
    let sigma = 0.15 * size as f64 + 0.35;
    let mut sum = 0.0;
    for (index, weight) in weights[..size].iter_mut().enumerate() {
        let normalized = (index as isize - radius) as f64 / sigma;
        *weight = (-0.5 * normalized * normalized).exp();
        sum += *weight;
    }
    for weight in &mut weights[..size] {
        *weight /= sum;
    }
}

fn blur_pixels<T: Copy + Into<f64>>(
    source: &[T],
    scratch: &mut [MaybeUninit<T>],
    output: &mut [MaybeUninit<T>],
    height: usize,
    width: usize,
    kernel_size: usize,
    cast: impl Fn(f64) -> T,
) {
    let mut weights = [0.0; MAX_KERNEL];
    gaussian_kernel(kernel_size, &mut weights);
    let weights = &weights[..kernel_size];
    let radius = (kernel_size / 2) as isize;
    let offset = |index| index as isize - radius;
    let plane_size = height * width;

    for ((input, intermediate), result) in source
        .chunks_exact(plane_size)
        .zip(scratch.chunks_exact_mut(plane_size))
        .zip(output.chunks_exact_mut(plane_size))
    {
        for y in 0..height {
            let from = &input[y * width..(y + 1) * width];
            let to = &mut intermediate[y * width..(y + 1) * width];
            for (x, pixel) in to.iter_mut().enumerate() {
                let mut value = 0.0;
                for (k, weight) in weights.iter().enumerate() {
                    value += from[reflected(x, offset(k), width)].into() * weight;
                }
                pixel.write(cast(value));
            }
        }

        for y in 0..height {
            for x in 0..width {
                let mut value = 0.0;
                for (k, weight) in weights.iter().enumerate() {
                    let sample = &intermediate[reflected(y, offset(k), height) * width + x];
                    // SAFETY: The horizontal pass initialized the complete intermediate plane.
                    value += unsafe { sample.assume_init() }.into() * weight;
                }
                result[y * width + x].write(cast(value));
            }
        }
    }
}

unsafe fn blur<T: Copy + Into<f64>>(
    source: *const T,
    source_len: usize,
    scratch: *mut T,
    scratch_len: usize,
    output: *mut T,
    output_len: usize,
    batch: usize,
    height: usize,
    width: usize,
    kernel_size: usize,
    cast: impl Fn(f64) -> T,
) -> i32 {
    let Some(elements) = count(batch, height, width) else {
        return INVALID_ARGUMENT;
    };
    if elements != source_len
        || elements != scratch_len
        || elements != output_len
        || kernel_size == 0
        || kernel_size % 2 == 0
        || kernel_size > MAX_KERNEL
    {
        return INVALID_ARGUMENT;
    }
    if elements == 0 {
        return 0;
    }
    if kernel_size / 2 >= height.min(width) {
        return INVALID_ARGUMENT;
    }
    let (Some(src), Some(temp), Some(dst)) = (
        limits(source, elements),
        limits(scratch, elements),
        limits(output, elements),
    ) else {
        return INVALID_ARGUMENT;
    };
    if !separate(src, temp) || !separate(src, dst) || !separate(temp, dst) {
        return INVALID_ARGUMENT;
    }

    status(|| {
        // SAFETY: The caller provides live, initialized source storage and
        // equally sized disjoint writable scratch and result storage.
        let source = unsafe { slice::from_raw_parts(source, elements) };
        let scratch =
            unsafe { slice::from_raw_parts_mut(scratch.cast::<MaybeUninit<T>>(), elements) };
        let output =
            unsafe { slice::from_raw_parts_mut(output.cast::<MaybeUninit<T>>(), elements) };
        blur_pixels(source, scratch, output, height, width, kernel_size, cast);
        0
    })
}

macro_rules! blur_export {
    ($name:ident, $scalar:ty) => {
        /// Apply Gaussian blur with reflected boundaries to contiguous BHW masks.
        ///
        /// # Safety
        /// Pointers must point at live buffers with the advertised element
        /// counts. Output and scratch must be writable and disjoint, and all
        /// buffers must be uncontended for the duration of the call.
        #[no_mangle]
        pub unsafe extern "C" fn $name(
            source: *const $scalar,
            source_len: usize,
            scratch: *mut $scalar,
            scratch_len: usize,
            output: *mut $scalar,
            output_len: usize,
            batch: usize,
            height: usize,
            width: usize,
            kernel_size: usize,
        ) -> i32 {
            // SAFETY: This wrapper uses the same buffer guarantees as blur.
            unsafe {
                blur(
                    source,
                    source_len,
                    scratch,
                    scratch_len,
                    output,
                    output_len,
                    batch,
                    height,
                    width,
                    kernel_size,
                    |v| v as $scalar,
                )
            }
        }
    };
}

blur_export!(mask_blur_f32, f32);
blur_export!(mask_blur_f64, f64);
