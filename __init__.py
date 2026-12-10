"""Compatible subset of ComfyUI Essentials 1.1.0 by Matteo Spinelli (MIT)."""


class MaskBlur:
    DESCRIPTION = "Applies Gaussian blur to a mask with reflected edges. This offline implementation computes in a local Rust library."
    RETURN_TYPES = ("MASK",)
    FUNCTION = "execute"
    CATEGORY = "essentials/mask"

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "mask": ("MASK",),
                "amount": ("INT", {"default": 6, "min": 0, "max": 256, "step": 1}),
                "device": (["auto", "cpu", "gpu"],),
            }
        }

    def execute(self, mask, amount, device):
        if amount == 0:
            return (mask,)
        from ._runtime import blur

        return (blur(mask, amount, device),)


class MaskFlip:
    DESCRIPTION = "Flips a mask horizontally, vertically, or along both axes."
    RETURN_TYPES = ("MASK",)
    FUNCTION = "execute"
    CATEGORY = "essentials/mask"

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {"mask": ("MASK",), "axis": (["x", "y", "xy"],)}}

    def execute(self, mask, axis):
        from ._runtime import flip

        return (flip(mask, axis),)


# Preserve existing workflow IDs. Load this subset in place of upstream Essentials.
NODE_CLASS_MAPPINGS = {"MaskBlur+": MaskBlur, "MaskFlip+": MaskFlip}
NODE_DISPLAY_NAME_MAPPINGS = {"MaskBlur+": "🔧 Mask Blur", "MaskFlip+": "🔧 Mask Flip"}
