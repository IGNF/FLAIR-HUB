import math
import re

import torch.nn as nn
import segmentation_models_pytorch as smp
import timm

from typing import Any, Dict, List
from pytorch_lightning.utilities.rank_zero import rank_zero_only


@rank_zero_only
def _log_window_change(arch: str, img_size: Any, default: int, window: int) -> None:
    print(
        f"[FLAIR-HUB] {arch}: window_size {default} does not tile the "
        f"{img_size}px feature maps; using window_size={window}."
    )


def _swinv2_window_kwargs(encoder: str, img_size: Any) -> Dict[str, Any]:
    """Return a ``window_size`` override for timm SwinV2 encoders when needed.

    Every stage resolution must be a multiple of the window or no larger than
    it. If the pretrained window does not satisfy this for ``img_size`` (an int
    or an ``(H, W)`` pair), the closest valid window is used, the larger one on
    ties. Other encoders get no override.
    """
    arch = encoder.removeprefix("tu-").split(".")[0]
    try:
        module = timm.models.model_entrypoint(arch).__module__
    except RuntimeError:
        return {}
    if not module.endswith(".swin_transformer_v2"):
        return {}

    sides = (
        (int(img_size),) * 2 if isinstance(img_size, int)
        else tuple(int(side) for side in img_size)
    )
    match = re.search(r"window(\d+)(?:to(\d+))?", arch)
    if match is None or any(side % 4 for side in sides):
        return {}
    default = int(match.group(2) or match.group(1))

    stage_sizes = []
    for side in sides:
        size = side // 4
        for _ in range(4):
            stage_sizes.append(size)
            size = (size + 1) // 2

    def tiles(window: int) -> bool:
        return all(size <= window or size % window == 0 for size in stage_sizes)

    if tiles(default):
        return {}
    window = min(
        (w for w in range(1, max(sides) // 4 + 1) if tiles(w)),
        key=lambda w: (abs(w - default), -w),
    )
    _log_window_change(arch, img_size, default, window)
    return {"window_size": window}


def match_swin_windows(module: nn.Module, state: Dict[str, Any]) -> List[str]:
    """Give timm Swin (v1) blocks the window size stored in their checkpoint.

    timm shrinks a stage's window to its feature-map size when the map is not
    larger than the window, and turns the shift off there. A model trained on
    small inputs (e.g. 64 px SPOT patches) therefore stores smaller relative
    position bias tables in its deeper stages than a model built for larger
    inputs. Each block whose saved table is smaller than the built one gets the
    saved window, without shift, as during training: the trained network then
    runs unchanged on larger inputs. Blocks that already match are left as is.

    Returns the names of the adapted blocks.
    """
    from timm.models.swin_transformer import SwinTransformerBlock

    adapted = []
    for name, block in module.named_modules():
        if not isinstance(block, SwinTransformerBlock):
            continue
        saved = state.get(f"{name}.attn.relative_position_bias_table")
        built = block.attn.relative_position_bias_table
        if saved is None or saved.shape == built.shape or saved.shape[0] >= built.shape[0]:
            continue
        side = (math.isqrt(saved.shape[0]) + 1) // 2
        if (2 * side - 1) ** 2 != saved.shape[0]:
            continue
        block.window_size = (side, side)
        block.shift_size = block.target_shift_size = (0, 0)
        block.window_area = side * side
        block.attn.set_window_size((side, side))
        block.register_buffer("attn_mask", None, persistent=False)
        adapted.append(name)
    return adapted


def _rejects_img_size(exc: TypeError) -> bool:
    """True when a constructor refused ``img_size`` (e.g. CNN backbones)."""
    return "img_size" in str(exc)


class TimmFeatureEncoder(nn.Module):
    """Minimal timm feature encoder with explicit stochastic-depth support."""

    def __init__(
        self,
        name: str,
        in_channels: int,
        pretrained: bool,
        drop_path_rate: float | None,
        img_size: int,
        extra_kwargs: Dict[str, Any] | None = None,
    ) -> None:
        super().__init__()
        kwargs = {
            "in_chans": in_channels,
            "features_only": True,
            "pretrained": pretrained,
        }
        if drop_path_rate is not None:
            kwargs["drop_path_rate"] = drop_path_rate
        size_kwargs = {"img_size": img_size, **(extra_kwargs or {})}
        try:
            self.model = timm.create_model(
                name.removeprefix("tu-"), **kwargs, **size_kwargs
            )
        except TypeError as exc:
            if not _rejects_img_size(exc):
                raise
            self.model = timm.create_model(name.removeprefix("tu-"), **kwargs)
        self.out_channels = [in_channels] + list(self.model.feature_info.channels())

    def forward(self, inputs):
        features = []
        for feature, channels in zip(self.model(inputs), self.out_channels[1:]):

            if (
                feature.ndim == 4
                and feature.shape[-1] == channels
                and feature.shape[1] != channels
            ):
                feature = feature.permute(0, 3, 1, 2).contiguous()
            features.append(feature)
        return [inputs] + features


class DecoderWrapper(nn.Module):
    """Handles sequential execution of the decoder and segmentation head."""

    def __init__(self, decoder: nn.Module, segmentation_head: nn.Module) -> None:
        """
        Initialize the DecoderWrapper with a decoder and a segmentation head.

        Args:
            decoder (nn.Module): The decoder module.
            segmentation_head (nn.Module): The segmentation head module.
        """
        super().__init__()
        self.decoder = decoder
        self.segmentation_head = segmentation_head

    def forward(self, *features: Any) -> nn.Module:
        """
        Perform a forward pass through the decoder and segmentation head.
        Args:
            *features (Any): Feature maps to be passed to the decoder.
        Returns:
            nn.Module: Output after passing through the segmentation head.
        """
        decoder_output = self.decoder(*features)
        return self.segmentation_head(decoder_output)


class FLAIR_Monotemp(nn.Module):
    """Monotemporal FLAIR model for segmentation."""

    def __init__(
        self,
        config: Dict[str, Any],
        channels: int = 3,
        classes: int = 19,
        img_size: int = 512,
        return_type: str = 'encoder'
    ) -> None:
        """
        Initialize the FLAIR_Monotemp model with the provided configuration.

        Args:
            config (Dict[str, Any]): Configuration dictionary for model setup.
            channels (int): Number of input channels (default is 3 for RGB).
            classes (int): Number of output classes for segmentation.
            img_size (int): Image size for model input.
            return_type (str): Specifies the model return type ('encoder', 'decoder').

        Raises:
            AssertionError: If `return_type` is not one of ['encoder', 'decoder'].
        """
        super().__init__()

        self.return_type = return_type
        assert self.return_type in ['encoder', 'decoder'],\
            'return_type should be one of ["encoder", "decoder"]'

        monotemp_config = config['models']['monotemp_model']
        encoder, decoder = monotemp_config['arch'].rsplit('-', 1)
        encoder_config = monotemp_config.get('encoder', {})
        encoder_weights = encoder_config.get('weights', 'imagenet')
        window_kwargs = _swinv2_window_kwargs(encoder, img_size)

        upernet_config = monotemp_config.get('upernet_decoder', {})
        custom_upernet_encoder = (
            self.return_type == 'encoder'
            and decoder.lower() == 'upernet'
            and str(upernet_config.get('implementation', 'smp')).lower()
            in {'flair_hub', 'custom'}
        )
        if custom_upernet_encoder:
            smp_model = None
            size_kwargs = {"img_size": img_size, **window_kwargs}
            for encoder_name in (encoder, 'tu-' + encoder):
                kwargs = {
                    "arch": "upernet",
                    "encoder_name": encoder_name,
                    "classes": classes,
                    "in_channels": channels,
                    "encoder_weights": encoder_weights,
                }
                if encoder_config.get('drop_path_rate') is not None:
                    kwargs['drop_path_rate'] = float(
                        encoder_config['drop_path_rate']
                    )
                try:
                    smp_model = smp.create_model(**kwargs, **size_kwargs)
                except KeyError:
                    continue
                except TypeError as exc:
                    if not _rejects_img_size(exc):
                        continue
                    try:
                        smp_model = smp.create_model(**kwargs)
                    except (KeyError, TypeError):
                        continue
                break
            if smp_model is not None:
                self.seg_model = smp_model.encoder
            else:
                self.seg_model = TimmFeatureEncoder(
                    encoder,
                    in_channels=channels,
                    pretrained=encoder_weights is not None,
                    drop_path_rate=encoder_config.get('drop_path_rate'),
                    img_size=img_size,
                    extra_kwargs=window_kwargs,
                )
            return

        last_error = None
        for encoder_name in (encoder, 'tu-' + encoder):
            for include_img_size in (True, False):
                kwargs = {
                    "arch": decoder,
                    "encoder_name": encoder_name,
                    "classes": classes,
                    "in_channels": channels,
                    "encoder_weights": encoder_weights,
                }
                if include_img_size:
                    kwargs["img_size"] = img_size
                    kwargs.update(window_kwargs)
                try:
                    self.seg_model = smp.create_model(**kwargs)
                    last_error = None
                    break
                except (KeyError, TypeError) as exc:
                    last_error = exc
            if last_error is None:
                break
        if last_error is not None:
            raise last_error

        if self.return_type == 'encoder':
            self.seg_model = self.seg_model.encoder
        elif self.return_type == 'decoder':
            self.seg_model = DecoderWrapper(self.seg_model.decoder, self.seg_model.segmentation_head)
