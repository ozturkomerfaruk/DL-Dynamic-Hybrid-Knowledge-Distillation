from collections import Counter

import pytest
import torch
from PIL import Image
from torch.utils.data import SequentialSampler
from torchvision import transforms

from src import dataset


class SampleCIFAR100:
    """Small labelled dataset that exercises the transforms without a download."""

    def __init__(self, root, *, train, transform, download=False):
        self.train = train
        self.transform = transform
        self.targets = [0, 1, 2] * (8 if train else 2)

    def __len__(self):
        return len(self.targets)

    def __getitem__(self, index):
        image = Image.new("RGB", (32, 32), (255, 128, 0))
        return self.transform(image), self.targets[index]


@pytest.fixture
def loaders_from_samples(monkeypatch, tmp_path):
    monkeypatch.setattr(dataset.datasets, "CIFAR100", SampleCIFAR100)

    def make_loaders(seed=42):
        return dataset.make_loaders(
            seed=seed, root=tmp_path, val_size=0.25, batch_size=4, download=False
        )

    return make_loaders


def test_split_stays_stratified_when_training_seed_changes(loaders_from_samples):
    train, val, test = loaders_from_samples()
    same_seed_train, _, _ = loaders_from_samples()
    other_seed_train, other_seed_val, _ = loaders_from_samples(seed=123)

    train_indices = train.dataset.indices
    val_indices = val.dataset.indices
    assert sorted(train_indices + val_indices) == list(range(24))
    assert train_indices == other_seed_train.dataset.indices
    assert val_indices == other_seed_val.dataset.indices

    targets = train.dataset.dataset.targets
    assert Counter(targets[index] for index in train_indices) == {0: 6, 1: 6, 2: 6}
    assert Counter(targets[index] for index in val_indices) == {0: 2, 1: 2, 2: 2}
    assert test.dataset.train is False
    assert len(test.dataset) == 6

    train_order = list(train.sampler)
    assert train_order == list(same_seed_train.sampler)
    assert train_order != list(other_seed_train.sampler)


def test_eval_loaders_are_sequential_and_use_only_eval_transforms(loaders_from_samples):
    train, val, test = loaders_from_samples()
    train_steps = train.dataset.dataset.transform.transforms
    assert isinstance(train_steps[0], transforms.RandomCrop)
    assert isinstance(train_steps[1], transforms.RandomHorizontalFlip)

    expected_channels = torch.tensor([
        (1 - 0.485) / 0.229,
        (128 / 255 - 0.456) / 0.224,
        (0 - 0.406) / 0.225,
    ])
    expected_images = expected_channels.reshape(1, 3, 1, 1).expand(4, 3, 64, 64)
    for loader, cifar in ((val, val.dataset.dataset), (test, test.dataset)):
        assert [type(step) for step in cifar.transform.transforms] == [
            transforms.Resize,
            transforms.ToTensor,
            transforms.Normalize,
        ]
        assert isinstance(loader.sampler, SequentialSampler)
        images, labels = next(iter(loader))
        torch.testing.assert_close(images, expected_images)
        assert labels.shape == (4,)
        assert labels.dtype == torch.long
