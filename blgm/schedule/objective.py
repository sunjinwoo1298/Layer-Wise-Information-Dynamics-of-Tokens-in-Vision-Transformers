"""KL divergence objective and teacher agreement diagnostic."""

import torch
import torch.nn.functional as F


def kl_divergence_to_teacher(
    teacher_logits: torch.Tensor,
    merged_logits: torch.Tensor,
) -> float:
    """Mean over batch of KL(p_teacher || p_merged) in fp32."""
    t_f = teacher_logits.float()
    m_f = merged_logits.float()
    p_t = F.softmax(t_f, dim=-1)
    log_p_t = F.log_softmax(t_f, dim=-1)
    log_p_m = F.log_softmax(m_f, dim=-1)
    kl = (p_t * (log_p_t - log_p_m)).sum(dim=-1).mean()
    return float(kl.item())


def teacher_agreement(
    teacher_logits: torch.Tensor,
    merged_logits: torch.Tensor,
) -> float:
    """Fraction of images where argmax(merged) == argmax(teacher)."""
    return float((teacher_logits.argmax(dim=-1) == merged_logits.argmax(dim=-1)).float().mean().item())
