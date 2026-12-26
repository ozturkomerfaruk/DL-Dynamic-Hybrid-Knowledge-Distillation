import pytest
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from src.train_teacher import run_epoch, save_checkpoint


class LogitModel(nn.Module):
    def forward(self, logits):
        assert not self.training
        assert not torch.is_grad_enabled()
        return logits, {}


def test_validation_weights_each_example_equally():
    logits = torch.tensor([[3.0, 0.0], [0.0, 3.0], [0.0, 3.0]])
    labels = torch.tensor([0, 1, 0])
    loader = DataLoader(TensorDataset(logits, labels), batch_size=2)
    criterion = nn.CrossEntropyLoss()

    loss, accuracy = run_epoch(LogitModel(), loader, criterion, torch.device("cpu"))

    assert loss == pytest.approx(criterion(logits, labels).item())
    assert accuracy == pytest.approx(2 / 3)


def test_checkpoint_can_be_replaced_and_loaded_as_a_state_dict(tmp_path):
    model = nn.Linear(2, 2)
    path = tmp_path / "teacher_best.pth"
    save_checkpoint(model, path)

    with torch.no_grad():
        model.bias.add_(1)
    save_checkpoint(model, path)

    recorded = torch.load(path, map_location="cpu", weights_only=True)
    torch.testing.assert_close(recorded, model.state_dict())
    assert list(tmp_path.iterdir()) == [path]
