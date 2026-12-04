import os
import sys
import torch
import rasterio
import traceback
import time
import datetime
import numpy as np

from typing import Dict, Tuple
from tqdm import tqdm
from torch.utils.data import DataLoader
from flair_hub.data.utils_data.padding import pad_collate_flair
from rasterio.io import DatasetReader
from rasterio.windows import Window
from rasterio.transform import from_origin
from scipy.ndimage import zoom

from flair_zonal_detection.config import (
                                            load_config,
                                            validate_config,
                                            config_recap_1, config_recap_2,
                                            resolve_inference_precision
)
from flair_hub.utils.messaging import Logger
from flair_zonal_detection.dataset import MultiModalSlicedDataset
from flair_zonal_detection.postprocess import (
                                                convert,
                                                convert_to_cog
)
from flair_zonal_detection.model_utils import (
                                                build_inference_model,
                                                compute_patch_sizes
)
from flair_zonal_detection.slicing import generate_patches_from_reference
from flair_zonal_detection.blending import SeamBlender
from flair_hub.utils.class_config import model_class_indices, class_codes, output_dtype


def prep_config(config_path: str) -> Dict:
    """
    Load and validate configuration, initialize logging and device.
    """
    config = load_config(config_path)
    validate_config(config)
    log_filename = os.path.join(
        config['output_path'],
        f"{config['output_name']}_{datetime.datetime.now().strftime('%Y%m%d_%H%M%S')}.log"
    )

    sys.stdout = Logger(filename=log_filename)
    print(f"\n[LOGGER] Writing logs to: {log_filename}")

    use_cuda = config.get("use_gpu", True) and torch.cuda.is_available()
    if config.get("use_gpu", True) and not use_cuda:
        print("[!] CUDA was requested but is unavailable; falling back to CPU.")
    config['device'] = torch.device("cuda" if use_cuda else "cpu")

    config_recap_1(config)
    config = initialize_geometry_and_resolutions(config)
    config_recap_2(config)
    config['output_type'] = config.get("output_type", "argmax")
    return config


def initialize_geometry_and_resolutions(config: Dict) -> Dict:
    """
    Determine bounding box and resolution consistency across all active modalities.
    Sets:
        - config['reference_resolution']
        - config['modality_resolutions']
        - config['image_bounds']
    Validates:
        - All bounds match (warn or fail if not)
    """
    modalities = config['modalities']
    active_mods = [mod for mod, is_active in modalities['inputs'].items() if is_active]

    resolutions = {}
    bounds = []
    reference_crs = None

    for mod in active_mods:
        path = modalities[mod]['input_img_path']
        with rasterio.open(path) as src:
            if src.crs is None or not src.crs.is_projected:
                raise ValueError(f'{mod}: a projected CRS in metres is required')
            if src.crs.linear_units not in {'metre', 'meter'}:
                raise ValueError(f'{mod}: CRS units must be metres')
            if reference_crs is None:
                reference_crs = src.crs
            if src.crs != reference_crs:
                raise ValueError(f'{mod}: all rasters must share the same CRS')
            if (src.transform.b != 0 or src.transform.d != 0 or src.transform.a <= 0
                    or src.transform.e >= 0 or not np.isclose(abs(src.res[0]), abs(src.res[1]))):
                raise ValueError(f'{mod}: north-up square pixels are required')
            resolutions[mod] = round(src.res[0], 5)
            bounds.append((mod, src.bounds))

            if 'image_shape_px' not in config:
                config['image_shape_px'] = {
                    'height': src.height,
                    'width': src.width
                }


    ref_mod, ref_bounds = bounds[0]
    for mod, b in bounds[1:]:
        if not np.allclose(b, ref_bounds, atol=1e-2, rtol=0):
            raise ValueError(
                f"[✗] Bounds mismatch between '{ref_mod}' and '{mod}':\n"
                f"  {ref_mod}: {ref_bounds}\n"
                f"  {mod}: {b}"
            )


    ref_mod, reference_resolution = min(resolutions.items(), key=lambda x: x[1])
    config['reference_modality'] = ref_mod
    config['reference_resolution'] = reference_resolution

    config['modality_resolutions'] = resolutions
    config['image_bounds'] = {
        'left': ref_bounds.left,
        'bottom': ref_bounds.bottom,
        'right': ref_bounds.right,
        'top': ref_bounds.top
    }

    tile_size_m = config['img_pixels_detection'] * reference_resolution
    margin_size_m = config['margin'] * reference_resolution
    config['tile_size_m'] = round(tile_size_m, 2)
    config['margin_size_m'] = round(margin_size_m, 2)

    return config


def prep_dataset(config: Dict, tiles_gdf, patch_sizes: Dict[str, int]) -> MultiModalSlicedDataset:
    """
    Prepare the dataset object from config and sliced patches.
    """
    active_mods = [m for m, active in config['modalities']['inputs'].items() if active]
    modality_cfgs = {m: config['modalities'][m] for m in active_mods}

    return MultiModalSlicedDataset(
        dataframe=tiles_gdf,
        modality_cfgs=modality_cfgs,
        patch_size_dict=patch_sizes,
        ref_date_str=config['multitemp_model_ref_date'],
        modalities_config=config
    )


def init_outputs(config: Dict, ref_img: DatasetReader) -> Tuple[Dict[str, DatasetReader], Dict[str, str]]:
    """
    Initialize output raster files per task. Adjusts dimensions and transform if resolution differs.
    """
    output_files = {}
    temp_paths = {}
    output_type = config['output_type']
    ref_res = config['reference_resolution']
    out_res = config.get("output_px_meters", ref_res)
    image_bounds = config['image_bounds']
    needs_rescale = abs(ref_res - out_res) > 1e-6

    for task_name in config['labels']:


        num_classes = len(config['labels_configs'][task_name]['value_name'])
        suffix = 'argmax' if output_type == 'argmax' else 'class-prob'
        out_path = os.path.join(
            config['output_path'],
            f"{config['output_name']}_{task_name}_{suffix}.tif"
        )

        if not needs_rescale:

            profile = ref_img.profile.copy()
            profile.update({
                "driver": "GTiff", # Force Gtiff
                "count": num_classes if output_type == "class_prob" else 1,
                "dtype": "uint8" if output_type == "class_prob" else output_dtype(config["labels_configs"][task_name]),
                "compress": "lzw"
            })
            profile.pop('photometric', None)
            profile.pop("nodata", None)
        else:

            out_height = int(round((image_bounds['top'] - image_bounds['bottom']) / out_res))
            out_width = int(round((image_bounds['right'] - image_bounds['left']) / out_res))
            transform = from_origin(image_bounds['left'], image_bounds['top'], out_res, out_res)

            profile = {
                "driver": "GTiff",
                "height": out_height,
                "width": out_width,
                "count": num_classes if output_type == "class_prob" else 1,
                "dtype": "uint8" if output_type == "class_prob" else output_dtype(config["labels_configs"][task_name]),
                "crs": ref_img.crs,
                "transform": transform,
                "compress": "lzw"
            }

        output_files[task_name] = rasterio.open(out_path, 'w', **profile)
        if output_type == 'class_prob':
            task_config = config['labels_configs'][task_name]
            active_codes = set(model_class_indices(task_config))
            for band, raw_code in enumerate(class_codes(task_config), start=1):
                output_files[task_name].set_band_description(
                    band, f"{raw_code}: {task_config['value_name'][raw_code]}"
                )
                output_files[task_name].update_tags(
                    band, class_id=raw_code, active_class=raw_code in active_codes
                )
        temp_paths[task_name] = out_path

    return output_files, temp_paths


def resample_prediction(prediction: np.ndarray, scale: float) -> np.ndarray:
    """
    Resample prediction using nearest-neighbor zoom.

    Pixels are aligned on their edges (grid_mode) and border pixels are
    replicated (mode='nearest'), so tile edges keep their predicted values.

    Handles both:
    - (H, W) for argmax
    - (C, H, W) for logits/class-probabilities
    """
    if prediction.ndim == 2:
        return zoom(prediction, zoom=scale, order=0, grid_mode=True, mode='nearest')
    elif prediction.ndim == 3:
        return zoom(prediction, zoom=(1, scale, scale), order=0, grid_mode=True, mode='nearest')
    else:
        raise ValueError(f"Unexpected prediction shape: {prediction.shape}")


def inference_and_write(
    model: torch.nn.Module,
    dataloader: DataLoader,
    tiles_gdf,
    config: Dict,
    output_files: Dict[str, DatasetReader],
    ref_img: DatasetReader
) -> None:
    """
    Run model inference and write predictions to raster files.
    Supports resampling logits to output_px_meters if different from reference_resolution.
    """
    device = config['device']
    margin_px = config['margin']
    tile_size = config['img_pixels_detection']
    output_type = config['output_type']
    ref_res = config['reference_resolution']
    out_res = config.get('output_px_meters', ref_res)
    needs_rescale = abs(ref_res - out_res) > 1e-6
    image_bounds = config['image_bounds']

    print("\n[ ] Starting inference and writing raster tiles...\n")
    output_codes = {
        task: np.asarray(model_class_indices(config['labels_configs'][task]), dtype=np.int64)
        for task in config['labels']
    }
    precision = resolve_inference_precision(config)
    amp_dtype = torch.bfloat16 if precision == 'bf16-mixed' else torch.float16
    use_amp = device.type == 'cuda' and precision != '32-true'

    blend_width = int(config.get('blend_width', 0))
    if blend_width and needs_rescale:
        print("[!] inference.blending is ignored when output_resolution differs from the "
              "reference resolution; seams are written as before.")
        blend_width = 0
    blenders = {}
    if blend_width:
        img_h = int(round((image_bounds['top'] - image_bounds['bottom']) / out_res))
        img_w = int(round((image_bounds['right'] - image_bounds['left']) / out_res))

        def core_rect(row):
            top = int(round((image_bounds['top'] - row['top']) / out_res))
            left = int(round((row['left'] - image_bounds['left']) / out_res))
            bottom = min(img_h, top + int(round((row['top'] - row['bottom']) / out_res)))
            right = min(img_w, left + int(round((row['right'] - row['left']) / out_res)))
            return top, left, bottom, right

        probe = SeamBlender((img_h, img_w), [], blend_width)
        tile_rects = [probe.extended_rect(core_rect(row)) for _, row in tiles_gdf.iterrows()]
        blenders = {task: SeamBlender((img_h, img_w), tile_rects, blend_width)
                    for task in config['labels']}

    def format_logits(task_name, logit_patch):
        """(C, h, w) float logits -> array written to the task raster."""
        if output_type == "argmax":
            prediction = convert(logit_patch, "argmax")
            return output_codes[task_name][prediction].astype(output_dtype(config["labels_configs"][task_name]))
        prediction = convert(logit_patch, output_type)
        restored = np.zeros(
            (len(config['labels_configs'][task_name]['value_name']), *prediction.shape[1:]),
            dtype=prediction.dtype
        )
        positions = {code: i for i, code in enumerate(class_codes(config['labels_configs'][task_name]))}
        restored[[positions[int(code)] for code in output_codes[task_name]]] = prediction
        return restored

    def writer(task_name):
        def write(array, rect):
            top, left, bottom, right = rect
            window = Window(col_off=left, row_off=top, width=right - left, height=bottom - top)
            array = array if array.ndim == 3 else array[None]
            for c in range(array.shape[0]):
                output_files[task_name].write(array[c], c + 1, window=window)
        return write

    for batch in tqdm(dataloader, file=sys.stdout):
        inputs = {
            mod: batch[mod].to(device)
            for mod in batch if mod not in ['index'] and not mod.endswith('_DATES')
        }
        for mod in batch:
            if mod.endswith('_DATES'):
                inputs[mod] = batch[mod].to(device)

        indices = batch['index'].cpu().numpy().flatten()
        rows = tiles_gdf.iloc[indices]

        with torch.inference_mode(), torch.autocast(
            device_type=device.type, dtype=amp_dtype, enabled=use_amp
        ):
            logits_tasks, _ = model(inputs)

        if blenders:
            for task_name, logits in logits_tasks.items():
                write = writer(task_name)
                for i in range(len(indices)):
                    row = rows.iloc[i]
                    rect = blenders[task_name].extended_rect(core_rect(row))
                    core_top, core_left = core_rect(row)[:2]
                    y0 = margin_px - (core_top - rect[0])
                    x0 = margin_px - (core_left - rect[1])
                    tile_logits = logits[i, :, y0:y0 + rect[2] - rect[0], x0:x0 + rect[3] - rect[1]]
                    if output_type == "argmax":
                        reduced = output_codes[task_name][tile_logits.argmax(0).cpu().numpy()][None].astype(
                            output_dtype(config["labels_configs"][task_name]))
                    else:
                        reduced = format_logits(task_name, tile_logits.float().cpu().numpy())
                    blenders[task_name].add(rect, tile_logits, reduced,
                                            lambda arr, t=task_name: format_logits(t, arr), write)
            continue

        for task_name, logits in logits_tasks.items():
            gpu_argmax = output_type == 'argmax'
            if gpu_argmax:
                predictions = logits[:, :, margin_px:tile_size - margin_px,
                                     margin_px:tile_size - margin_px].argmax(dim=1, keepdim=True)
                predictions = predictions.cpu().numpy()
            else:
                logits = logits.float().cpu().numpy()

            for i, idx in enumerate(indices):
                row = rows.iloc[i]

                if not gpu_argmax:
                    logit_patch = logits[i, :, margin_px:tile_size - margin_px, margin_px:tile_size - margin_px]
                res_ref = config["reference_resolution"]
                res_out = config.get("output_px_meters", res_ref)
                needs_rescale = abs(res_out - res_ref) > 1e-6
                scale = res_ref / res_out if needs_rescale else 1.0

                if output_type == "argmax":
                    prediction = predictions[i] if gpu_argmax else convert(logit_patch, "argmax")
                    prediction = output_codes[task_name][prediction].astype(output_dtype(config["labels_configs"][task_name]))
                    if needs_rescale:
                        prediction = resample_prediction(prediction, scale)
                else:
                    if needs_rescale:
                        logit_patch = resample_prediction(logit_patch, scale)
                    prediction = convert(logit_patch, output_type)
                    restored = np.zeros(
                        (len(config['labels_configs'][task_name]['value_name']),
                         *prediction.shape[1:]), dtype=prediction.dtype
                    )
                    positions = {code: i for i, code in enumerate(class_codes(config['labels_configs'][task_name]))}
                    restored[[positions[int(code)] for code in output_codes[task_name]]] = prediction
                    prediction = restored


                left = row['left']
                top = row['top']
                left_px = int(round((left - image_bounds['left']) / out_res))
                top_px  = int(round((image_bounds['top'] - top) / out_res))


                height_px = prediction.shape[-2]
                width_px  = prediction.shape[-1]


                img_height = int(round((image_bounds['top'] - image_bounds['bottom']) / out_res))
                img_width  = int(round((image_bounds['right'] - image_bounds['left']) / out_res))


                if top_px + height_px > img_height:
                    height_px = img_height - top_px
                if left_px + width_px > img_width:
                    width_px = img_width - left_px

                if height_px <= 0 or width_px <= 0:
                    print(f"[!] Skipping tile {row['id']} — window out of bounds.")
                    continue


                prediction = prediction[..., :height_px, :width_px]
                window = Window(col_off=left_px, row_off=top_px, width=width_px, height=height_px)


                if output_type == "argmax":
                    output_files[task_name].write(prediction[0], 1, window=window)
                else:
                    for c in range(prediction.shape[0]):
                        output_files[task_name].write(prediction[c], c + 1, window=window)

    for task_name, blender in blenders.items():
        blender.flush(lambda arr, t=task_name: format_logits(t, arr), writer(task_name))

    for dst in output_files.values():
        dst.close()


def postpro_outputs(temp_paths: Dict[str, str], config: Dict) -> None:
    """
    Convert output rasters to Cloud Optimized GeoTIFFs (COG) if requested.
    """
    if config.get("cog_conversion", False):
        for task_name, temp_path in temp_paths.items():
            cog_path = temp_path.replace(".tif", "_COG.tif")
            convert_to_cog(temp_path, cog_path)
            print(f"\n[✓] Converted to COG: {cog_path}")


def run_inference(config_path: str) -> None:
    """
    Main entry point to run inference from a config file.
    """
    try:
        start_total = time.time()
        config = prep_config(config_path)
        start_slice = time.time()
        tiles_gdf = generate_patches_from_reference(config)
        print(f"[✓] Sliced into {len(tiles_gdf)} tiles in {time.time() - start_slice:.2f}s")

        start_model = time.time()
        patch_sizes = compute_patch_sizes(config)

        model = build_inference_model(config, patch_sizes).to(config['device'])
        print(f"[✓] Loaded model and checkpoint in {time.time() - start_model:.2f}s")

        dataset = prep_dataset(config, tiles_gdf, patch_sizes)
        dataloader = DataLoader(dataset, batch_size=config['batch_size'], num_workers=config['num_worker'], collate_fn=pad_collate_flair)

        ref_img = rasterio.open(config['modalities'][config['reference_modality']]['input_img_path'])
        output_files, temp_paths = init_outputs(config, ref_img)

        start_infer = time.time()
        inference_and_write(model, dataloader, tiles_gdf, config, output_files, ref_img)
        print(f"[✓] Inference completed in {time.time() - start_infer:.2f}s")

        postpro_outputs(temp_paths, config)

        print(f"\n[✓] Total time: {time.time() - start_total:.2f}s")
        print(f"\n[✓] Inference complete. Rasters written to: {list(temp_paths.values())}\n")

    except Exception:
        print("\n[✗] Inference failed with an error:")
        print("-" * 60)
        traceback.print_exc()
        print("-" * 60)
        raise
    finally:
        sys.stdout = sys.__stdout__

        sys.stderr = sys.__stderr__
