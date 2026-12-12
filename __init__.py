"""Plate-preserving composite. A tracked foreground holdout overrides the replacement."""
import json


class ProtectedSubjectComposite:
    RETURN_TYPES = ("IMAGE", "MASK")
    RETURN_NAMES = ("composite", "effective_matte")
    FUNCTION = "compose"
    CATEGORY = "shot tools/compositing"

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {"plate": ("IMAGE",), "replacement": ("IMAGE",), "subject": ("MASK",)},
                "optional": {"holdout": ("MASK",)}}

    def compose(self, plate, replacement, subject, holdout=None):
        import torch
        if plate.shape != replacement.shape or plate.ndim != 4 or plate.shape[-1] != 3:
            raise ValueError("Plate and replacement must be registered RGB batches of identical shape")
        def matte(m):
            if m.shape != plate.shape[:3] or not torch.isfinite(m).all():
                raise ValueError("One finite aligned matte per frame required (no broadcasting or resizing)")
            return m.to(plate).clamp(0, 1)
        weight = matte(subject)
        if holdout is not None:
            weight = weight * (1 - matte(holdout))
        alpha = weight.unsqueeze(-1)
        return torch.where(alpha == 0, plate, torch.lerp(plate, replacement.to(plate), alpha)), weight


class TrackSeedMask:
    RETURN_TYPES = ("MASK", "STRING")
    RETURN_NAMES = ("tracked_mask", "report")
    FUNCTION = "track"
    CATEGORY = "shot tools/compositing"

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {"plate": ("IMAGE",), "first_mask": ("MASK",),
                             "max_fb_error_px": ("FLOAT", {"default": 1.5, "min": 0.1, "max": 8.0}),
                             "min_survival": ("FLOAT", {"default": 0.80, "min": 0.1, "max": 1.0})}}

    def track(self, plate, first_mask, max_fb_error_px, min_survival):
        import cv2
        import numpy as np
        import torch
        if (plate.ndim != 4 or plate.shape[-1] != 3 or len(plate) < 1 or
                tuple(first_mask.shape) != (1, *plate.shape[1:3])):
            raise ValueError("Need one seed mask aligned to the first RGB frame")
        def gray(i):
            rgb = plate[i].detach().clamp(0, 1).mul(255).byte().cpu().numpy()
            return cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
        mask = first_mask[0].detach().float().cpu().numpy().clip(0, 1)
        if not np.isfinite(mask).all() or mask.sum() < 1:
            raise ValueError("Empty or invalid first mask")
        y, x = np.indices(mask.shape, dtype=np.float32)
        prev, masks, fractions = gray(0), [mask], []
        initial_area = float(mask.sum())
        for i in range(1, len(plate)):
            cur = gray(i)
            def flow(a, b):
                return cv2.calcOpticalFlowFarneback(a, b, None, .5, 3, 19, 3, 5, 1.2, 0)
            back, forward = flow(cur, prev), flow(prev, cur)
            xx, yy = x + back[..., 0], y + back[..., 1]
            mapped = cv2.remap(mask, xx, yy, cv2.INTER_LINEAR)
            roundtrip = back + cv2.remap(forward, xx, yy, cv2.INTER_LINEAR)
            valid = np.linalg.norm(roundtrip, axis=-1) <= max_fb_error_px
            ratio = float((mapped * valid).sum() / max(float(mapped.sum()), 1.0))
            if ratio < min_survival or mapped.sum() < initial_area * 0.35:
                raise ValueError(f"Tracking unreliable at frame {i}; split here and seed again")
            mask = mapped * valid
            masks.append(mask)
            fractions.append(round(ratio, 4))
            prev = cur
        return torch.from_numpy(np.stack(masks)), json.dumps({"frames":len(masks),"fb_survival":fractions})


NODE_CLASS_MAPPINGS = {"DramaProtectedSubjectComposite": ProtectedSubjectComposite, "DramaTrackSeedMask": TrackSeedMask}
NODE_DISPLAY_NAME_MAPPINGS = {"DramaProtectedSubjectComposite":"Protected Subject Composite", "DramaTrackSeedMask":"Track Seed Mask (Short Shot)"}
