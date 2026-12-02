"""Synthetic checks for the C1 model variants and the evaluation harness contract."""

from unittest.mock import patch

import torch
from torch import nn

from src.models.missing import MissingFusionClassifier, drop_modalities


class BiasedEncoder(nn.Module):
    out_dim = 2

    def forward(self, inputs):
        return inputs + 1


def fusion_inputs(model, batch):
    captured = []
    with model.classifier.register_forward_pre_hook(lambda _, args: captured.append(args[0])):
        output = model(batch)
    assert output.shape == (len(batch["image"]), 2)
    return captured[0]


def test_masks_after_encoding():
    batch = {
        "text": torch.tensor([[0.0, 0.0], [5.0, 6.0]]),
        "image": torch.tensor([[1.0, 2.0], [0.0, 0.0]]),
        "image_avail": torch.tensor([1.0, 0.0]),
        "text_avail": torch.tensor([0.0, 1.0]),
    }
    expected = torch.tensor([[0.0, 0.0, 2.0, 3.0, 1.0, 0.0],
                             [6.0, 7.0, 0.0, 0.0, 0.0, 1.0]])
    for use_indicators in (True, False):
        model = MissingFusionClassifier(
            BiasedEncoder(), 2, image_encoder=BiasedEncoder(),
            modality_dropout=1.0, use_indicators=use_indicators,
        ).eval()
        actual = fusion_inputs(model, batch)
        torch.testing.assert_close(actual, expected if use_indicators else expected[:, :4])


def test_dropout_is_training_only_and_never_drops_both():
    draw = torch.tensor([0.0, 0.15, 0.30, 0.90])
    with patch("src.models.missing.torch.rand", return_value=draw):
        complete = torch.ones(4, dtype=torch.bool)
        image, text = drop_modalities(complete, complete, 0.30)
        assert image.tolist() == [False, True, True, True]
        assert text.tolist() == [True, False, True, True]
        image, text = drop_modalities(torch.tensor([False, True, True, True]), complete, 1.0)
        assert (image | text).all() and not (image & text).any()

        batch = {name: torch.zeros(4, 2) for name in ("text", "image")}
        batch.update(image_avail=complete.float(), text_avail=complete.float())
        model = MissingFusionClassifier(BiasedEncoder(), 2, image_encoder=BiasedEncoder(),
                                        modality_dropout=1.0)
        train_features = fusion_inputs(model.train(), batch)
        eval_features = fusion_inputs(model.eval(), batch)
        torch.testing.assert_close(train_features[:, -2:].sum(1), torch.ones(4))
        torch.testing.assert_close(eval_features[:, -2:], torch.ones(4, 2))
        torch.testing.assert_close(batch["image_avail"], torch.ones(4))
        torch.testing.assert_close(batch["text_avail"], torch.ones(4))


if __name__ == "__main__":
    for test in (test_masks_after_encoding, test_dropout_is_training_only_and_never_drops_both):
        test()
        print(f"PASS {test.__name__}")
