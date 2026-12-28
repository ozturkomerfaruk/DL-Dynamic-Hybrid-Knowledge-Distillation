import csv
import json

import numpy as np
import pytest
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from evaluate import CheckpointSpec, coarse_accuracy_from_cm, evaluate_checkpoints
from src.evaluator import evaluate, load_model_for_eval, summarize_confusion_matrix
from src.models.student import StudentModel
from src.models.teacher import TeacherModel
from src.trainer import save_checkpoint


class _FixedLogitsModel(nn.Module):
    def __init__(self, logits_table: torch.Tensor) -> None:
        super().__init__()
        self.register_buffer("logits_table", logits_table)
        self.was_training_during_forward = False
        self.grad_enabled_during_forward = False

    def forward(self, indices: torch.Tensor) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        self.was_training_during_forward = self.training
        self.grad_enabled_during_forward = torch.is_grad_enabled()
        return self.logits_table[indices], {}


def test_evaluate_computes_exact_classification_and_top5_metrics():
    # 6 samples, 6 classes:
    # sample 0: true 0, pred 0 (correct top1 & top5)
    # sample 1: true 1, pred 1 (correct top1 & top5)
    # sample 2: true 2, pred 2 (correct top1 & top5)
    # sample 3: true 3, pred 0 (wrong top1, true class 3 is rank 2 -> correct top5)
    # sample 4: true 4, pred 1 (wrong top1, true class 4 is rank 6 -> wrong top5)
    # sample 5: true 5, pred 5 (correct top1 & top5)
    logits = torch.tensor(
        [
            [10.0, 1.0, 0.0, 0.0, 0.0, 0.0],
            [0.0, 10.0, 1.0, 0.0, 0.0, 0.0],
            [0.0, 0.0, 10.0, 1.0, 0.0, 0.0],
            [8.0, 1.0, 0.5, 5.0, 0.2, 0.1],
            [4.0, 9.0, 3.0, 2.0, -5.0, 1.0],
            [0.0, 0.0, 0.0, 0.0, 1.0, 10.0],
        ],
        dtype=torch.float32,
    )
    labels = torch.tensor([0, 1, 2, 3, 4, 5], dtype=torch.long)
    loader = DataLoader(TensorDataset(torch.arange(6), labels), batch_size=2, shuffle=False)

    model = _FixedLogitsModel(logits)
    model.train()
    metrics = evaluate(model, loader, torch.device("cpu"), num_classes=6, return_details=True)

    assert not model.was_training_during_forward
    assert not model.grad_enabled_during_forward
    assert metrics["num_samples"] == 6
    assert metrics["accuracy"] == pytest.approx(4 / 6)
    assert metrics["top5_accuracy"] == pytest.approx(5 / 6)
    # Precision per class: c0=1/2, c1=1/2, c2=1, c3=0, c4=0, c5=1 -> macro = 3/6 = 0.5
    assert metrics["precision"] == pytest.approx(0.5)
    # Recall per class: c0=1, c1=1, c2=1, c3=0, c4=0, c5=1 -> macro = 4/6
    assert metrics["recall"] == pytest.approx(4 / 6)
    # F1 per class: c0=2/3, c1=2/3, c2=1, c3=0, c4=0, c5=1 -> macro = (10/3)/6 = 5/9
    assert metrics["f1"] == pytest.approx(5 / 9)
    assert metrics["loss"] > 0.0
    assert metrics["confusion_matrix"].shape == (6, 6)
    assert metrics["confusion_matrix"].sum() == 6
    assert metrics["confusion_matrix"][3, 0] == 1
    assert metrics["confusion_matrix"][4, 1] == 1
    assert metrics["predictions"].tolist() == [0, 1, 2, 0, 1, 5]


def test_evaluate_rejects_empty_loader():
    empty_loader = DataLoader(TensorDataset(torch.empty(0, 3, 64, 64), torch.empty(0, dtype=torch.long)))
    with pytest.raises(ValueError, match="empty"):
        evaluate(StudentModel(), empty_loader, torch.device("cpu"))


def test_summarize_confusion_matrix_and_coarse_accuracy():
    cm = np.array(
        [
            [8, 2, 0, 0],
            [1, 9, 0, 0],
            [0, 3, 5, 2],
            [0, 0, 1, 9],
        ]
    )
    summary = summarize_confusion_matrix(cm, class_names=["a", "b", "c", "d"], top_k_pairs=2)
    assert summary["worst_classes"][0]["class_name"] == "c"
    assert summary["worst_classes"][0]["recall"] == pytest.approx(0.5)
    assert summary["top_confused_pairs"][0]["true_name"] == "c"
    assert summary["top_confused_pairs"][0]["pred_name"] == "b"
    assert summary["top_confused_pairs"][0]["count"] == 3

    # Fine classes {0,1} -> coarse 0; {2,3} -> coarse 1
    # Only the 3 errors from fine 2 -> fine 1 cross coarse boundaries; 37/40 stay in coarse class.
    coarse_acc = coarse_accuracy_from_cm(cm, {0: 0, 1: 0, 2: 1, 3: 1})
    assert coarse_acc == pytest.approx(37 / 40)


def test_load_model_for_eval_and_evaluate_checkpoints_pipeline(tmp_path):
    teacher_ckpt = tmp_path / "teacher_best.pth"
    student_ckpt = tmp_path / "student_seed42.pth"
    save_checkpoint(TeacherModel(pretrained=False), teacher_ckpt)
    save_checkpoint(StudentModel(), student_ckpt)

    reloaded = load_model_for_eval("student", student_ckpt, torch.device("cpu"))
    assert not reloaded.training

    with pytest.raises(ValueError, match="Unsupported model_type"):
        load_model_for_eval("unknown", student_ckpt, torch.device("cpu"))

    gen = torch.Generator().manual_seed(0)
    images = torch.randn(4, 3, 64, 64, generator=gen)
    labels = torch.tensor([0, 1, 2, 3], dtype=torch.long)
    loader = DataLoader(TensorDataset(images, labels), batch_size=2, shuffle=False)

    specs = [
        CheckpointSpec("main", "E0", "teacher", 42, "teacher_best", "teacher", teacher_ckpt),
        CheckpointSpec("main", "E1", "baseline", 42, "student_seed42", "student", student_ckpt),
    ]
    rows = evaluate_checkpoints(
        specs,
        loader,
        torch.device("cpu"),
        results_dir=tmp_path / "results",
        cm_archive_path=tmp_path / "cms.npz",
    )
    assert len(rows) == 2

    csv_path = tmp_path / "results" / "test_metrics_per_run.csv"
    summary_path = tmp_path / "results" / "test_confusion_summary.json"
    assert csv_path.exists()
    assert summary_path.exists()
    assert (tmp_path / "cms.npz").exists()

    with csv_path.open() as f:
        saved = list(csv.DictReader(f))
    assert len(saved) == 2
    assert {r["run"] for r in saved} == {"teacher_best", "student_seed42"}

    summary = json.loads(summary_path.read_text())
    assert set(summary) == {"teacher_best", "student_seed42"}
    archive = np.load(tmp_path / "cms.npz")
    assert archive["teacher_best"].shape == (100, 100)
    assert archive["student_seed42"].shape == (100, 100)
