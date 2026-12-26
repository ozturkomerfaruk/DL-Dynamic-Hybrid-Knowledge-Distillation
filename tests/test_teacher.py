import torch

from src.models.teacher import TeacherModel


def test_teacher_returns_resnet_logits_and_distillation_features():
    teacher = TeacherModel(pretrained=False).eval()
    images = torch.rand(2, 3, 64, 64)

    with torch.inference_mode():
        logits, features = teacher(images)
        backbone_logits = teacher.model(images)

    assert logits.shape == (2, 100)
    assert set(features) == {"stage2", "stage3"}
    assert features["stage2"].shape == (2, 128, 8, 8)
    assert features["stage3"].shape == (2, 256, 4, 4)
    torch.testing.assert_close(logits, backbone_logits)
