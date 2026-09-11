import torch
import torch.nn as nn

class FocalLoss(nn.Module):
    def __init__(
        self,
        gamma: float = 2.0,
        num_neg: int = None,
        num_pos: int = None,
        alpha: float = None,
        reduction: str = "sum"
    ):
        super().__init__()
        self.gamma = gamma
        self.reduction = reduction
        self.alpha = 0.75

        #if alpha is not None:
        #    self.alpha = alpha
        #elif num_neg is not None and num_pos is not None:
        #    self.alpha = num_neg / (num_neg + num_pos)
        #else:
        #    self.alpha = 0.25

    def forward(self, preds: torch.Tensor, labels: torch.Tensor):
        eps = 1e-7
        preds = torch.clamp(preds, min=eps, max=1.0 - eps)

        p_t = preds * labels + (1 - preds) * (1 - labels)
        alpha_t = self.alpha * labels + (1 - self.alpha) * (1 - labels)
        modulating_factor = torch.pow(1 - p_t, self.gamma)

        loss = - alpha_t * modulating_factor * torch.log(p_t)

        if self.reduction == "sum":
            return loss.sum()
        elif self.reduction == "mean":
            return loss.mean()
        else:
            return loss