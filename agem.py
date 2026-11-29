"""Average Gradient Episodic Memory (A-GEM) gradient projection."""
import torch


class AGEM:
    """Project the current-task gradient against a memory reference gradient."""

    def __init__(self, model):
        self.parameters = tuple(parameter for parameter in model.parameters()
                                if parameter.requires_grad)

    @torch.no_grad()
    def capture_reference_gradients(self):
        """Copy the gradients produced by a reference-memory minibatch."""
        gradients = tuple(
            torch.zeros_like(parameter) if parameter.grad is None else parameter.grad.detach().clone()
            for parameter in self.parameters
        )
        if not all(torch.isfinite(gradient).all() for gradient in gradients):
            raise RuntimeError('Nonfinite A-GEM reference gradient.')
        return gradients

    @torch.no_grad()
    def project(self, reference_gradients):
        """Project in place when the current and reference gradients conflict.

        Given the current gradient g and reference gradient g_ref, A-GEM solves

            min ||g_projected - g||^2 / 2
            subject to dot(g_projected, g_ref) >= 0.

        Returns whether projection was applied and the dot product before it.
        """
        if len(reference_gradients) != len(self.parameters):
            raise ValueError('Reference gradients do not match the model parameters.')

        current_gradients = tuple(
            torch.zeros_like(parameter) if parameter.grad is None else parameter.grad
            for parameter in self.parameters
        )
        if not all(torch.isfinite(gradient).all() for gradient in current_gradients):
            raise RuntimeError('Nonfinite A-GEM current gradient.')

        dot_product = sum(
            (current * reference).sum()
            for current, reference in zip(current_gradients, reference_gradients)
        )
        if dot_product >= 0:
            return False, float(dot_product)

        reference_norm = sum(
            reference.square().sum() for reference in reference_gradients
        )
        if not torch.isfinite(reference_norm) or reference_norm <= 0:
            raise RuntimeError('A-GEM reference gradient has invalid zero norm.')

        coefficient = float(dot_product / reference_norm)
        for parameter, reference in zip(self.parameters, reference_gradients):
            if parameter.grad is None:
                parameter.grad = reference.mul(-coefficient)
            else:
                parameter.grad.add_(reference, alpha=-coefficient)

        if not all(torch.isfinite(parameter.grad).all() for parameter in self.parameters):
            raise RuntimeError('Nonfinite A-GEM projected gradient.')

        projected_dot_product = sum(
            (parameter.grad * reference).sum()
            for parameter, reference in zip(self.parameters, reference_gradients)
        )
        tolerance = 1e-6 * max(1., float(reference_norm))
        if float(projected_dot_product) < -tolerance:
            raise RuntimeError('A-GEM projection failed to satisfy its constraint.')

        return True, float(dot_product)


def test_projection():
    """Small deterministic check for both projection branches."""
    model = torch.nn.Linear(2, 1, bias=False)
    agem = AGEM(model)

    model.weight.grad = torch.tensor([[1., 2.]])
    reference = (torch.tensor([[1., 0.]]),)
    projected, dot_product = agem.project(reference)
    assert not projected and dot_product == 1.
    assert torch.equal(model.weight.grad, torch.tensor([[1., 2.]]))

    model.weight.grad = torch.tensor([[-1., 2.]])
    projected, dot_product = agem.project(reference)
    assert projected and dot_product == -1.
    assert torch.equal(model.weight.grad, torch.tensor([[0., 2.]]))
