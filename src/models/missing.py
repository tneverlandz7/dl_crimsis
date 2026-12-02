"""Part C1 fusion with representation masking and training-time modality dropout."""

import torch
from torch import nn

from src.models.fusion import FusionClassifier


def drop_modalities(
    image_avail: torch.Tensor, text_avail: torch.Tensor, probability: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Drop exactly one modality with probability p on each complete training example."""
    draw = torch.rand(image_avail.shape, device=image_avail.device)
    complete = image_avail & text_avail
    drop_image = complete & (draw < probability / 2)
    drop_text = complete & (draw >= probability / 2) & (draw < probability)
    return image_avail & ~drop_image, text_avail & ~drop_text


class MissingFusionClassifier(FusionClassifier):
    """Reuse the Part A encoder/MLP layout with optional availability indicators."""

    def __init__(
        self,
        text_encoder: nn.Module,
        num_classes: int,
        *,
        image_encoder: nn.Module,
        modality_dropout: float = 0.0,
        use_indicators: bool = True,
    ):
        if not 0 <= modality_dropout <= 1:
            raise ValueError("modality_dropout must be in [0, 1]")
        super().__init__(text_encoder, num_classes, image_encoder, extra_features=2 if use_indicators else 0)
        self.modality_dropout = modality_dropout
        self.use_indicators = use_indicators

    def forward(self, batch: dict[str, torch.Tensor]) -> torch.Tensor:
        image_avail = batch["image_avail"].bool()
        text_avail = batch["text_avail"].bool()
        if self.training and self.modality_dropout:
            image_avail, text_avail = drop_modalities(image_avail, text_avail, self.modality_dropout)

        text = self.text_encoder(batch["text"])
        image = self.image_encoder(batch["image"])
        features = [
            text.masked_fill(~text_avail[:, None], 0),
            image.masked_fill(~image_avail[:, None], 0),
        ]
        if self.use_indicators:
            features.extend([image_avail[:, None].to(text.dtype), text_avail[:, None].to(text.dtype)])
        return self.classifier(torch.cat(features, dim=1))
