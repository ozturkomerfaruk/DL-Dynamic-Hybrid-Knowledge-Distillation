"""1x1 convolution adapters that project student feature maps to teacher channels."""

from collections.abc import Mapping

from torch import Tensor, nn

DEFAULT_STAGE_CHANNELS: dict[str, tuple[int, int]] = {
    "stage2": (32, 128),
    "stage3": (96, 256),
}


class FeatureAdapters(nn.Module):
    """Project student stage channels to teacher stage channels without changing spatial size."""

    def __init__(
        self,
        stage_channels: Mapping[str, tuple[int, int]] | None = None,
    ) -> None:
        super().__init__()
        channels = DEFAULT_STAGE_CHANNELS if stage_channels is None else stage_channels
        if not channels:
            raise ValueError("stage_channels must not be empty")

        adapters: dict[str, nn.Module] = {}
        for stage, (in_channels, out_channels) in channels.items():
            if in_channels <= 0 or out_channels <= 0:
                raise ValueError(f"channel counts for '{stage}' must be positive")
            adapters[stage] = nn.Conv2d(
                in_channels=in_channels,
                out_channels=out_channels,
                kernel_size=1,
                bias=False,
            )
        self.adapters = nn.ModuleDict(adapters)

    def forward(self, features: Mapping[str, Tensor]) -> dict[str, Tensor]:
        unknown = [name for name in features if name not in self.adapters]
        if unknown:
            raise ValueError(f"unknown feature stages: {', '.join(unknown)}")
        return {
            name: self.adapters[name](feature)
            for name, feature in features.items()
        }
