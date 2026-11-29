"""Diagonal, task-wise EWC; quadratic terms compressed without changing gradients."""
import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, Subset


class EWC:
    def __init__(self):
        self.precision = {}
        self.center = {}

    def penalty(self, model):
        if not self.precision:
            return next(model.parameters()).new_zeros(())
        return sum((self.precision[n] * (p.float() - self.center[n]).square()).sum()
                   for n, p in model.named_parameters()) * .5

    @torch.no_grad()
    def consolidate(self, model, fisher):
        for name, parameter in model.named_parameters():
            fresh = fisher[name]
            assert torch.isfinite(fresh).all() and (fresh >= 0).all()
            if name not in self.precision:
                self.precision[name] = fresh.clone()
                self.center[name] = parameter.detach().float().clone()
            else:
                old = self.precision[name]
                total = old + fresh
                # Weighted center exactly preserves the gradient of the sum of
                # per-task quadratic penalties; constants are omitted.
                fraction = torch.where(total > 0, fresh / total.clamp_min(1e-30), 0.)
                self.center[name].add_(fraction * (parameter.detach().float() - self.center[name]))
                self.precision[name] = total


def estimate_fisher(model, dataset, current, end, seed):
    """80 examples/task, 16/class; average squared PER-EXAMPLE score gradients.

    Sample one target from the model distribution for each example. BN has no
    running statistics, so a score is conditional on its fixed batch context.
    No mean-batch gradient is squared, no validation or replay example is used.
    """
    rng = np.random.default_rng(seed)
    labels = np.asarray(dataset.targets)
    indices = np.concatenate([rng.choice(current[labels[current] == label], 16, replace=False)
                              for label in range(end - 5, end)])
    indices = rng.permutation(indices)
    generator = torch.Generator().manual_seed(seed + 1)
    loader = DataLoader(Subset(dataset, indices.tolist()), batch_size=16, shuffle=False,
                        num_workers=0, generator=torch.Generator().manual_seed(seed + 2))
    names, parameters = zip(*model.named_parameters())
    fisher = {n: torch.zeros_like(p, dtype=torch.float32) for n, p in zip(names, parameters)}
    model.eval()
    used = 0
    for images, _ in loader:
        # Full precision prevents AMP scaling/underflow from contaminating Fisher.
        logits = model(images.cuda())[:, :end].float()
        targets = torch.multinomial(logits.detach().softmax(1).cpu(), 1,
                                    generator=generator).squeeze(1).cuda()
        losses = nn.functional.cross_entropy(logits, targets, reduction='none')
        for i in range(len(images)):
            gradients = torch.autograd.grad(losses[i], parameters, retain_graph=i < len(images) - 1)
            for n, grad in zip(names, gradients):
                assert torch.isfinite(grad).all(), 'Nonfinite per-example Fisher gradient'
                fisher[n].add_(grad.detach().float().square(), alpha=1 / len(indices))
            used += 1
    assert used == 80
    total = sum(float(f.sum()) for f in fisher.values())
    assert np.isfinite(total) and total > 0
    assert fisher['conv1.weight'].sum() > 0, 'Fisher must protect the backbone, not only the head'
    # Future output rows must be unconstrained.
    assert fisher['fc.weight'][end:].count_nonzero() == 0
    assert fisher['fc.bias'][end:].count_nonzero() == 0
    return fisher, dict(samples=used, indices=indices.tolist(), trace=total,
                        max_diagonal=max(float(f.max()) for f in fisher.values()),
                        estimator='model-sampled per-example diagonal Fisher; FP32; batch context 16')


def test_quadratic_compression():
    model = nn.Linear(2, 1, bias=False)
    state = EWC()
    with torch.no_grad():
        model.weight.copy_(torch.tensor([[1., 2.]]))
    first = model.weight.detach().clone()
    f1 = torch.tensor([[2., 0.]])
    state.consolidate(model, {'weight': f1})
    assert state.penalty(model) == 0
    with torch.no_grad():
        model.weight.copy_(torch.tensor([[3., 4.]]))
    second = model.weight.detach().clone()
    f2 = torch.tensor([[1., 5.]])
    state.consolidate(model, {'weight': f2})
    with torch.no_grad():
        model.weight.copy_(torch.tensor([[5., 6.]]))
    actual, = torch.autograd.grad(state.penalty(model), model.weight)
    expected = f1 * (model.weight - first) + f2 * (model.weight - second)
    assert torch.allclose(actual, expected)
    assert not any(t.requires_grad for t in state.center.values())
