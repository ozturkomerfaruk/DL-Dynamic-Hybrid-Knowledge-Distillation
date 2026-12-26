"""Response-based knowledge distillation from teacher class scores."""

import math

from torch import Tensor
from torch.nn import functional as F


def response_loss(
    student_logits: Tensor,
    teacher_logits: Tensor,
    temperature: float = 4.0,
) -> Tensor:
    """Return T²-scaled KL(teacher || student) for each image in the batch."""
    if not math.isfinite(temperature) or temperature <= 0:
        raise ValueError("temperature must be positive and finite")
    if student_logits.ndim != 2 or student_logits.shape != teacher_logits.shape:
        raise ValueError("student and teacher logits must share shape (batch, classes)")

    teacher_probs = F.softmax(teacher_logits.detach() / temperature, dim=1)
    student_log_probs = F.log_softmax(student_logits / temperature, dim=1)
    per_class = F.kl_div(student_log_probs, teacher_probs, reduction="none")
    return per_class.sum(dim=1) * temperature**2
