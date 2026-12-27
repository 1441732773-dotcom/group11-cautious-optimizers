"""LaProp ablation based on timm 1.0.22, timm/optim/laprop.py (Apache-2.0).
https://github.com/huggingface/pytorch-image-models/blob/v1.0.22/timm/optim/laprop.py
Adapted for dense gradients and standard weight decay. Separate masking from rescaling.
"""
import torch
from timm.optim.laprop import LaProp


class MaskOnlyLaProp(LaProp):
    @staticmethod
    def update_direction(momentum, mask):
        return momentum * mask

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()
        for group in self.param_groups:
            beta1, beta2 = group["betas"]
            lr = group["lr"]
            if group["corrected_weight_decay"]:
                raise ValueError("Use standard weight decay for this comparison")
            for param in group["params"]:
                grad = param.grad
                if grad is None:
                    continue
                state = self.state[param]
                if not state:
                    state.update(step=0, exp_avg=torch.zeros_like(param),
                                 exp_avg_sq=torch.zeros_like(param),
                                 exp_avg_lr_1=0., exp_avg_lr_2=0.)
                state["step"] += 1
                variance = state["exp_avg_sq"]
                variance.mul_(beta2).addcmul_(grad, grad, value=1 - beta2)
                state["exp_avg_lr_1"] = beta1 * state["exp_avg_lr_1"] + (1 - beta1) * lr
                state["exp_avg_lr_2"] = beta2 * state["exp_avg_lr_2"] + (1 - beta2)
                correction = state["exp_avg_lr_1"] / lr if lr else 1.
                denom = variance.div(state["exp_avg_lr_2"]).sqrt_().add_(group["eps"])
                momentum = state["exp_avg"]
                momentum.mul_(beta1).add_(grad / denom, alpha=lr * (1 - beta1))
                # Keep the full history. Modify only this step's parameter update.
                mask = (momentum * grad > 0).to(grad.dtype)
                param.add_(self.update_direction(momentum, mask), alpha=-1 / correction)
                if group["weight_decay"]:
                    param.add_(param, alpha=-lr * group["weight_decay"])
        return loss


class ScaleOnlyLaProp(MaskOnlyLaProp):
    @staticmethod
    def update_direction(momentum, mask):
        # Measure agreement per tensor but keep even the conflicting coordinates.
        return momentum / mask.mean().clamp_min(1e-3)


def check_mask():
    # A small reversal leaves the first two coordinates in conflict.
    outputs = []
    for cls, cautious in ((MaskOnlyLaProp, True), (LaProp, True), (ScaleOnlyLaProp, True), (LaProp, False)):
        param = torch.nn.Parameter(torch.zeros(4))
        opt = cls([param], lr=.01, caution=cautious)
        param.grad = torch.ones(4)
        opt.step()
        before = param.detach().clone()
        param.grad = torch.tensor([-.1, -.1, 1., 1.])
        opt.step()
        outputs.append(param.detach() - before)
    masked, full, scaled, base = outputs
    assert torch.equal(masked[:2], torch.zeros(2))
    assert (masked[2:] < 0).all()
    torch.testing.assert_close(full, 2 * masked)
    torch.testing.assert_close(scaled, 2 * base)
    assert (scaled[:2] != 0).all()
    for count in (0, 1, 4):
        mask = (torch.arange(4) < count).float()
        step = ScaleOnlyLaProp.update_direction(torch.ones(4), mask)
        torch.testing.assert_close(step, torch.full((4,), 1 / max(count / 4, .001)))
    print("PASS: scale-only and baseline updates", scaled, base)
    print("PASS: mask-only and normalized updates", masked, full)


if __name__ == "__main__":
    check_mask()
