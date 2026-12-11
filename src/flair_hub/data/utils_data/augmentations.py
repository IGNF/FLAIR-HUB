import hashlib

import numpy as np
import cv2


def _pad_to_size_numpy(
    x: np.ndarray,
    target_h: int,
    target_w: int,
    pad_value: float = 0,
) -> np.ndarray:
    """
    Pad spatial dimensions of an array.

    Supported shapes:
        [C, H, W]
        [T, C, H, W]
    """
    if x.ndim == 3:
        _, h, w = x.shape
        pad_h = max(0, target_h - h)
        pad_w = max(0, target_w - w)

        return np.pad(
            x,
            pad_width=((0, 0), (0, pad_h), (0, pad_w)),
            mode="constant",
            constant_values=pad_value,
        )

    if x.ndim == 4:
        _, _, h, w = x.shape
        pad_h = max(0, target_h - h)
        pad_w = max(0, target_w - w)

        return np.pad(
            x,
            pad_width=((0, 0), (0, 0), (0, pad_h), (0, pad_w)),
            mode="constant",
            constant_values=pad_value,
        )

    return x


def _crop_spatial_numpy(
    x: np.ndarray,
    y0: int,
    x0: int,
    crop_h: int,
    crop_w: int,
) -> np.ndarray:
    """
    Crop spatial dimensions of an array.

    Supported shapes:
        [C, H, W]
        [T, C, H, W]
    """
    if x.ndim == 3:
        return x[:, y0 : y0 + crop_h, x0 : x0 + crop_w]

    if x.ndim == 4:
        return x[:, :, y0 : y0 + crop_h, x0 : x0 + crop_w]

    return x


def _hflip_numpy(x: np.ndarray) -> np.ndarray:
    """
    Horizontally flip spatial dimensions.
    """
    if x.ndim == 3:
        return x[:, :, ::-1].copy()

    if x.ndim == 4:
        return x[:, :, :, ::-1].copy()

    return x


def _vflip_numpy(x: np.ndarray) -> np.ndarray:
    """
    Vertically flip spatial dimensions.
    """
    if x.ndim == 3:
        return x[:, ::-1, :].copy()

    if x.ndim == 4:
        return x[:, :, ::-1, :].copy()

    return x


def _production_crop_bbox(
    image: np.ndarray,
    crop_size: tuple[int, int],
    rng,
) -> tuple[int, int, int, int]:
    """Sample a top-left position for random spatial cropping."""
    crop_h, crop_w = crop_size
    height, width = image.shape[-2:]
    margin_h = max(height - crop_h, 0)
    margin_w = max(width - crop_w, 0)
    y0 = int(rng.randint(0, margin_h + 1))
    x0 = int(rng.randint(0, margin_w + 1))
    return y0, x0, min(crop_h, height), min(crop_w, width)


def _production_random_crop_bbox(
    image: np.ndarray,
    label: np.ndarray,
    crop_size: tuple[int, int],
    cat_max_ratio: float,
    ignore_index: int,
    rng,
) -> tuple[int, int, int, int]:
    """Sample a crop whose dominant class stays below ``cat_max_ratio``.

    Up to ten candidates are checked; if all are rejected, a last candidate is
    drawn and returned without checking.
    """
    crop_bbox = _production_crop_bbox(image, crop_size, rng)
    for _ in range(10):
        y0, x0, crop_h, crop_w = crop_bbox
        label_crop = label[..., y0:y0 + crop_h, x0:x0 + crop_w]
        labels, counts = np.unique(label_crop, return_counts=True)
        counts = counts[labels != ignore_index]
        if (
            len(counts) > 1
            and counts.max() / counts.sum() < cat_max_ratio
        ):
            break
        crop_bbox = _production_crop_bbox(image, crop_size, rng)

    return crop_bbox


def _production_convert(
    image: np.ndarray,
    alpha: float = 1.0,
    beta: float = 0.0,
) -> np.ndarray:
    """Return ``image * alpha + beta`` clipped to [0, 255] as uint8."""
    converted = image.astype(np.float32) * alpha + beta
    return np.clip(converted, 0, 255).astype(np.uint8)


def _production_photometric_distortion(
    image: np.ndarray,
    rng,
    *,
    brightness_delta: float = 32,
    contrast_range: tuple[float, float] = (0.5, 1.5),
    saturation_range: tuple[float, float] = (0.5, 1.5),
    hue_delta: int = 18,
) -> np.ndarray:
    """Apply brightness/contrast/saturation/hue to a declared pseudo-RGB input."""
    # uint8 from the start: patches are read as float32, and OpenCV's float HSV uses
    # S in [0, 1] and H in [0, 360), which the uint8 saturation/hue steps below would corrupt
    # whenever brightness and contrast were not drawn first.
    image_hwc = np.ascontiguousarray(
        np.clip(np.rint(np.moveaxis(image, 0, -1)), 0, 255).astype(np.uint8)
    )

    if int(rng.randint(2)):
        image_hwc = _production_convert(
            image_hwc,
            beta=float(rng.uniform(-brightness_delta, brightness_delta)),
        )

    contrast_first = int(rng.randint(2)) == 1
    if contrast_first and int(rng.randint(2)):
        image_hwc = _production_convert(
            image_hwc,
            alpha=float(rng.uniform(*contrast_range)),
        )

    if int(rng.randint(2)):
        hsv = cv2.cvtColor(image_hwc, cv2.COLOR_RGB2HSV)
        hsv[..., 1] = _production_convert(
            hsv[..., 1],
            alpha=float(rng.uniform(*saturation_range)),
        )
        image_hwc = cv2.cvtColor(hsv, cv2.COLOR_HSV2RGB)

    if int(rng.randint(2)):
        hsv = cv2.cvtColor(image_hwc, cv2.COLOR_RGB2HSV)
        sampled_hue_delta = int(rng.randint(-hue_delta, hue_delta))
        hsv[..., 0] = (
            hsv[..., 0].astype(np.int16) + sampled_hue_delta
        ) % 180
        image_hwc = cv2.cvtColor(hsv, cv2.COLOR_HSV2RGB)

    if not contrast_first and int(rng.randint(2)):
        image_hwc = _production_convert(
            image_hwc,
            alpha=float(rng.uniform(*contrast_range)),
        )

    return np.moveaxis(image_hwc, -1, 0)


def _production_resize(
    array: np.ndarray,
    height: int,
    width: int,
    *,
    is_label: bool,
) -> np.ndarray:
    """Resize CHW data: nearest neighbour for labels, bilinear otherwise."""
    interpolation = cv2.INTER_NEAREST if is_label else cv2.INTER_LINEAR
    leading_shape = array.shape[:-2]
    planes = array.reshape((-1, *array.shape[-2:]))
    channels = [
        cv2.resize(
            channel,
            (width, height),
            interpolation=interpolation,
        )
        for channel in planes
    ]
    return np.stack(channels, axis=0).reshape(
        (*leading_shape, height, width)
    ).astype(array.dtype, copy=False)


def _production_rotate(
    array: np.ndarray,
    angle: float,
    *,
    is_label: bool,
) -> np.ndarray:
    """Rotate about the centre without expanding bounds (borders: 0, labels: -100)."""
    height, width = array.shape[-2:]
    center = ((width - 1) * 0.5, (height - 1) * 0.5)
    matrix = cv2.getRotationMatrix2D(center, -angle, 1.0)
    interpolation = cv2.INTER_NEAREST if is_label else cv2.INTER_LINEAR
    border_value = -100 if is_label else 0

    leading_shape = array.shape[:-2]
    planes = array.reshape((-1, height, width))
    channels = []
    for channel in planes:
        channels.append(
            cv2.warpAffine(
                channel,
                matrix,
                (width, height),
                flags=interpolation,
                borderMode=cv2.BORDER_CONSTANT,
                borderValue=border_value,
            )
        )
    return np.stack(channels, axis=0).reshape(
        (*leading_shape, height, width)
    ).astype(array.dtype, copy=False)


def _apply_production_radiometry(
    value: np.ndarray,
    modality: str,
    radiometry: dict,
    rng,
) -> np.ndarray:
    """Apply radiometry with channel positions interpreted as pseudo-RGB."""
    mode = radiometry.get("mode", "hsv")
    if mode == "gain_offset":
        channels = value.shape[0] if value.ndim == 3 else value.shape[1]
        shape = (channels, 1, 1) if value.ndim == 3 else (1, channels, 1, 1)
        gain = rng.uniform(*radiometry.get("per_band_gain_range", [0.9, 1.1]), size=shape)
        offset = rng.uniform(*radiometry.get("per_band_offset_range", [0.0, 0.0]), size=shape)
        global_gain_range = radiometry.get("global_gain_range")
        if global_gain_range is not None:
            # One factor for every band and date: brightness/contrast, band ratios unchanged.
            gain = gain * float(rng.uniform(*global_gain_range))
        return (value.astype(np.float32) * gain + offset).astype(np.float32)
    if not np.isfinite(value).all() or value.min() < 0 or value.max() > 255:
        raise ValueError(
            f"{modality}: HSV requires values in [0,255]; use gain_offset for native radiometry"
        )
    parameters = {
        "brightness_delta": float(radiometry.get("brightness_delta", 32)),
        "contrast_range": tuple(radiometry.get("contrast_range", [0.5, 1.5])),
        "saturation_range": tuple(radiometry.get("saturation_range", [0.5, 1.5])),
        "hue_delta": int(radiometry.get("hue_delta", 18)),
    }
    if value.ndim == 3 and value.shape[0] == 3:
        return _production_photometric_distortion(value, rng, **parameters)
    if value.ndim == 4 and value.shape[1] == 3:
        return np.stack([
            _production_photometric_distortion(frame, rng, **parameters)
            for frame in value
        ])
    raise ValueError(
        f"Configured HSV radiometry for {modality} requires exactly three channels"
    )


def _fork_rng_without_advancing(rng, namespace: str) -> np.random.RandomState:
    """Derive a deterministic per-modality RNG without advancing ``rng``."""
    digest = hashlib.sha256(namespace.encode("utf-8"))
    if hasattr(rng, "get_state"):
        state = rng.get_state()
        digest.update(str(state[0]).encode("ascii"))
        digest.update(np.asarray(state[1], dtype=np.uint32).tobytes())
        digest.update(repr(state[2:]).encode("ascii"))
    elif hasattr(rng, "bit_generator"):
        digest.update(repr(rng.bit_generator.state).encode("utf-8"))
    else:
        raise TypeError(
            "Configured augmentations require a NumPy RandomState, Generator, "
            "or numpy.random module"
        )
    seed = int.from_bytes(digest.digest()[:4], "little")
    return np.random.RandomState(seed)


def apply_resolution_blur(
    array: np.ndarray,
    settings: dict,
    *,
    rng=None,
) -> np.ndarray:
    """Simulate a coarser GSD on the same pixel grid: detail is lost, object size is kept.

    The input is area-downsampled to a simulated GSD, then restored bilinearly to
    its pixel grid. Supports [C, H, W] and [T, C, H, W]. One simulated GSD is
    sampled per call and shared across all bands and temporal frames. Labels must
    never be passed to this function.
    """
    if rng is None:
        rng = np.random
    if array.ndim not in (3, 4):
        return array

    probability = float(settings.get("probability", 1.0))
    if not 0.0 <= probability <= 1.0:
        raise ValueError("resolution_blur.probability must be in [0, 1]")
    if float(rng.random()) >= probability:
        return array

    native = float(settings["native_gsd"])
    simulated = settings.get("simulated_gsd", {})
    low, high = map(float, simulated["range"])
    mean = float(simulated["mean"])
    std = float(simulated["std"])
    weight = float(simulated["normal_share"])
    if native <= 0 or high < low or low < native:
        raise ValueError("resolution_blur needs 0 < native_gsd <= simulated_gsd.range[0] <= range[1]")
    if not 0 <= weight <= 1 or std <= 0:
        raise ValueError("resolution_blur needs simulated_gsd.normal_share in [0, 1] and std > 0")

    if float(rng.random()) < weight:
        # Rejection sampling gives an actual truncated normal (not clipped tails).
        for _ in range(10000):
            candidate = float(rng.normal(mean, std))
            if low <= candidate <= high:
                target = candidate
                break
        else:
            raise ValueError("Cannot sample truncated normal: check mean/std/range")
    else:
        target = float(rng.uniform(low, high))

    h, w = array.shape[-2:]
    new_h = max(1, min(h, int(round(h * native / target))))
    new_w = max(1, min(w, int(round(w * native / target))))
    if (new_h, new_w) == (h, w):
        return array

    original_dtype = array.dtype
    planes = array.reshape(-1, h, w)
    result = []
    for plane in planes:
        reduced = cv2.resize(
            plane.astype(np.float32), (new_w, new_h), interpolation=cv2.INTER_AREA
        )
        restored = cv2.resize(
            reduced, (w, h), interpolation=cv2.INTER_LINEAR
        )
        result.append(restored)
    output = np.stack(result, axis=0).reshape(array.shape)
    if np.issubdtype(original_dtype, np.integer):
        info = np.iinfo(original_dtype)
        output = np.clip(np.rint(output), info.min, info.max)
    return output.astype(original_dtype, copy=False)


def apply_configured_augmentations(
    batch: dict,
    input_keys: list[str],
    label_keys: list[str],
    config: dict,
    *,
    rng=None,
) -> dict:
    """Apply the configured augmentations to inputs and labels.

    ``config`` is the resolved top-level ``augmentation`` section. Geometry is
    sampled once and applied through relative crop positions, so modalities keep
    their native resolutions. The same transform is applied to every temporal
    frame and every segmentation task. ``per_modality`` settings (resolution blur,
    radiometry) only change input pixel values and are never applied to labels.

    Order: resolution blur, zoom, crop, flips, radiometry, rotation.
    """
    if rng is None:
        rng = np.random

    geometry = config.get("geometry", {})
    zoom_range = geometry.get("zoom_range", [1.0, 1.0])
    crop = geometry.get("crop", {})
    flip = geometry.get("flip", {})
    rotation = geometry.get("rotation", {})
    per_modality = config.get("per_modality", {})
    label_set = set(label_keys)
    spatial_keys = [
        key for key in input_keys + label_keys
        if key in batch
        and isinstance(batch[key], np.ndarray)
        and batch[key].ndim in (3, 4)
    ]
    if not spatial_keys:
        return batch

    # Separate random stream: does not change the geometry/radiometry draws.
    for key, modality_settings in per_modality.items():
        settings = modality_settings.get("resolution_blur", {})
        if not settings.get("enabled", False) or key not in batch:
            continue
        if key in label_set:
            raise ValueError(f"Resolution blur must not be applied to label {key}")
        modality_rng = _fork_rng_without_advancing(rng, f"spatial_resolution:{key}")
        batch[key] = apply_resolution_blur(
            batch[key], settings, rng=modality_rng
        )

    original_sizes = {key: batch[key].shape[-2:] for key in spatial_keys}
    zoom_low, zoom_high = zoom_range
    scale = float(rng.uniform(zoom_low, zoom_high))
    for key in spatial_keys:
        height, width = original_sizes[key]
        batch[key] = _production_resize(
            batch[key],
            max(1, int(height * scale)),
            max(1, int(width * scale)),
            is_label=key in label_set,
        )

    reference_key = crop.get("reference_task")
    if reference_key not in label_set or reference_key not in batch:
        reference_key = next((key for key in label_keys if key in batch), spatial_keys[0])
    reference = batch[reference_key]
    target_h, target_w = original_sizes[reference_key]

    cat_max_ratio = float(crop.get("max_class_share", 1.0))
    ignore_index = -100
    ref_h, ref_w = reference.shape[-2:]
    if reference_key in label_set:
        y0, x0, _, _ = _production_random_crop_bbox(
            reference,
            reference,
            (target_h, target_w),
            cat_max_ratio,
            ignore_index,
            rng,
        )
    else:
        y0, x0, _, _ = _production_crop_bbox(
            reference, (target_h, target_w), rng
        )
    ref_margin_h = max(ref_h - target_h, 0)
    ref_margin_w = max(ref_w - target_w, 0)
    y_rel = y0 / ref_margin_h if ref_margin_h else 0.0
    x_rel = x0 / ref_margin_w if ref_margin_w else 0.0

    for key in spatial_keys:
        current_h, current_w = batch[key].shape[-2:]
        crop_h, crop_w = original_sizes[key]
        margin_h = max(current_h - crop_h, 0)
        margin_w = max(current_w - crop_w, 0)
        key_y0 = (
            y0 if margin_h == ref_margin_h
            else int(round(y_rel * margin_h)) if margin_h else 0
        )
        key_x0 = (
            x0 if margin_w == ref_margin_w
            else int(round(x_rel * margin_w)) if margin_w else 0
        )
        batch[key] = _crop_spatial_numpy(
            batch[key],
            key_y0,
            key_x0,
            min(crop_h, current_h),
            min(crop_w, current_w),
        )

    hflip_probability = float(flip.get("horizontal_probability", 0.0))
    vflip_probability = float(flip.get("vertical_probability", 0.0))
    if hflip_probability == 0.0 and vflip_probability == 0.0:
        # Double flip (no-op) keeps the random stream identical whether flips are used or not.
        if float(rng.random()) < 0.5:
            for key in spatial_keys:
                batch[key] = _hflip_numpy(_hflip_numpy(batch[key]))
    else:
        if float(rng.random()) < hflip_probability:
            for key in spatial_keys:
                batch[key] = _hflip_numpy(batch[key])
        if float(rng.random()) < vflip_probability:
            for key in spatial_keys:
                batch[key] = _vflip_numpy(batch[key])

    radiometry_items = [
        (key, modality_settings["radiometry"])
        for key, modality_settings in per_modality.items()
        if modality_settings.get("radiometry", {}).get("enabled", False) and key in batch
    ]
    aerial_radiometry = next(
        (item for item in radiometry_items if item[0] == "AERIAL_RGBI"),
        None,
    )
    if aerial_radiometry is not None:
        key, radiometry = aerial_radiometry
        batch[key] = _apply_production_radiometry(
            batch[key], key, radiometry, rng
        )

    rotate = float(rng.random()) < float(rotation.get("probability", 0.0))
    angle_low, angle_high = rotation.get("degrees", [0.0, 0.0])
    angle = float(rng.uniform(angle_low, angle_high))

    for key, radiometry in radiometry_items:
        if key == "AERIAL_RGBI":
            continue
        modality_rng = _fork_rng_without_advancing(rng, f"radiometry:{key}")
        batch[key] = _apply_production_radiometry(
            batch[key], key, radiometry, modality_rng
        )

    if rotate:
        for key in spatial_keys:
            batch[key] = _production_rotate(
                batch[key], angle, is_label=key in label_set
            )
    return batch


def pad_sample_to_original_sizes(
    batch: dict,
    target_sizes: dict[str, tuple[int, int]],
    label_keys: list[str],
) -> dict:
    """Restore native spatial sizes after scale/crop augmentation."""
    label_set = set(label_keys)
    for key, (height, width) in target_sizes.items():
        if key in batch:
            batch[key] = _pad_to_size_numpy(
                batch[key],
                height,
                width,
                pad_value=-100 if key in label_set else 0,
            )
    return batch
