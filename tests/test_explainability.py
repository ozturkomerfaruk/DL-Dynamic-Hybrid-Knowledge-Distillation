import numpy as np
import pytest
import torch

from src.explainability import (
    cam_cosine_similarity,
    cam_pearson_correlation,
    denormalize_image,
    generate_gradcam,
    select_gradcam_cases,
)
from src.models.student import StudentModel
from src.models.teacher import TeacherModel


@pytest.mark.parametrize("model_cls", (TeacherModel, StudentModel))
def test_generate_gradcam_returns_normalized_64x64_map_and_clears_grads(model_cls):
    model = model_cls(pretrained=False) if model_cls is TeacherModel else model_cls()
    gen = torch.Generator().manual_seed(7)
    image = torch.randn(3, 64, 64, generator=gen)

    # Also verify it works even when invoked inside torch.no_grad().
    with torch.no_grad():
        cam = generate_gradcam(model, image, class_index=5, device=torch.device("cpu"))

    assert cam.shape == (64, 64)
    assert cam.dtype == np.float32
    assert np.isfinite(cam).all()
    assert float(cam.min()) >= 0.0
    assert float(cam.max()) <= 1.0 + 1e-6
    assert all(p.grad is None for p in model.parameters())


def test_generate_gradcam_validates_inputs():
    student = StudentModel()
    with pytest.raises(ValueError, match="Expected image shape"):
        generate_gradcam(student, torch.randn(2, 3, 64, 64), 0, torch.device("cpu"))
    with pytest.raises(ValueError, match="class_index"):
        generate_gradcam(student, torch.randn(3, 64, 64), 100, torch.device("cpu"))
    with pytest.raises(KeyError, match="Stage"):
        generate_gradcam(student, torch.randn(3, 64, 64), 0, torch.device("cpu"), stage="missing")


def test_cam_similarity_and_denormalize():
    cam = np.array([[0.1, 0.5], [0.8, 1.0]], dtype=np.float32)
    assert cam_cosine_similarity(cam, cam) == pytest.approx(1.0)
    assert cam_pearson_correlation(cam, cam) == pytest.approx(1.0)
    assert cam_cosine_similarity(np.zeros((2, 2)), cam) == pytest.approx(0.0)

    rgb = denormalize_image(torch.zeros(3, 8, 8))
    assert rgb.shape == (8, 8, 3)
    assert float(rgb.min()) >= 0.0 and float(rgb.max()) <= 1.0


def test_select_gradcam_cases_covers_all_four_categories():
    labels = np.array([0, 1, 2, 3, 4, 5], dtype=np.int64)
    preds = {
        "teacher": np.array([0, 1, 2, 3, 4, 5]),
        "baseline": np.array([0, 9, 9, 3, 9, 9]),
        "response": np.array([0, 1, 2, 3, 4, 9]),
        "feature": np.array([0, 1, 2, 3, 4, 9]),
        "attention": np.array([0, 1, 2, 3, 4, 9]),
        "hybrid_fixed": np.array([0, 1, 2, 3, 4, 9]),
        "hybrid_dynamic": np.array([0, 9, 2, 9, 9, 9]),
    }
    confs = {k: np.full(6, 0.9, dtype=np.float32) for k in preds}
    cases = select_gradcam_cases(labels, preds, confs, per_category=1)
    categories = [c["category"] for c in cases]
    assert categories == [
        "all_correct",
        "teacher_correct_baseline_wrong",
        "dynamic_correct_baseline_wrong",
        "dynamic_wrong",
    ]
    assert len({c["test_index"] for c in cases}) == 4
