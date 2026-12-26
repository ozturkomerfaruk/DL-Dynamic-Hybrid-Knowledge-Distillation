import torch

from src.models.student import StudentModel


def test_student_returns_mobilenet_logits_and_distillation_features():
    student = StudentModel().eval()
    images = torch.rand(2, 3, 64, 64)

    with torch.inference_mode():
        logits, features = student(images)
        backbone_logits = student.model(images)
        stage2 = student.model.features[:7](images)
        stage3 = student.model.features[7:14](stage2)

    assert logits.shape == (2, 100)
    assert set(features) == {"stage2", "stage3"}
    assert features["stage2"].shape == (2, 32, 8, 8)
    assert features["stage3"].shape == (2, 96, 4, 4)
    torch.testing.assert_close(logits, backbone_logits)
    torch.testing.assert_close(features["stage2"], stage2)
    torch.testing.assert_close(features["stage3"], stage3)
