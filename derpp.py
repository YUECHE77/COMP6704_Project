"""Dark Experience Replay++ for the continual-learning experiments."""
import numpy as np
import torch
from torch import nn
from torch.utils.data import Dataset

from replay import make_buffer


class IndexedSubset(Dataset):
    """A dataset subset that also returns each original dataset index."""

    def __init__(self, dataset, indices):
        self.dataset = dataset
        self.indices = tuple(int(index) for index in indices)

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, position):
        index = self.indices[position]
        image, target = self.dataset[index]
        return image, target, index


class ReplayWithLogits(Dataset):
    """Replay examples paired with the logits stored along their trajectory."""

    def __init__(self, dataset, indices, stored_logits):
        self.dataset = dataset
        self.indices = tuple(int(index) for index in indices)
        logits = []
        for index in self.indices:
            if index not in stored_logits:
                raise RuntimeError('DER++ sampled an example without stored logits.')
            output = stored_logits[index]
            if output.ndim != 1:
                raise RuntimeError('DER++ stored logits have an invalid shape.')
            if not torch.isfinite(output).all():
                raise RuntimeError('DER++ stored logits are nonfinite.')
            logits.append(output)
        self.logits = torch.stack(logits)

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, position):
        image, target = self.dataset[self.indices[position]]
        return image, target, self.logits[position]


class DERPP:
    """Maintain DER++ memory and compute its three loss components."""

    def __init__(self, alpha=0.5, beta=0.5, capacity=2000):
        if alpha <= 0 or beta <= 0:
            raise ValueError('DER++ alpha and beta must both be positive.')
        self.alpha = float(alpha)
        self.beta = float(beta)
        self.capacity = int(capacity)
        self.indices = np.array([], dtype=int)
        self.logits = {}
        self._next_indices = None
        self._next_logits = None
        self._capture_epoch = None

    def start_task(self, current, targets, seed, epochs):
        """Choose the next balanced memory before observing the current task."""
        if self._next_indices is not None:
            raise RuntimeError('The previous DER++ task was not finalized.')
        if epochs <= 0:
            raise ValueError('DER++ requires at least one training epoch.')
        next_indices = make_buffer(
            self.indices, current, targets, seed, capacity=self.capacity,
        )
        if len(next_indices) != self.capacity:
            raise RuntimeError('DER++ memory does not have the expected capacity.')

        retained = set(self.indices).intersection(next_indices)
        new_indices = sorted(set(next_indices).difference(retained))
        task_marker = int(np.max(targets[current])) + 1
        generator = np.random.default_rng(seed + 600000 + task_marker)
        self._next_indices = next_indices
        self._next_logits = {int(index): self.logits[int(index)] for index in retained}
        self._capture_epoch = {
            int(index): int(epoch)
            for index, epoch in zip(
                new_indices, generator.integers(0, epochs, size=len(new_indices))
            )
        }

    def capture(self, indices, logits, epoch):
        """Store pre-update logits at a sampled point along the training trajectory."""
        if self._next_indices is None:
            raise RuntimeError('DER++ has no active task.')
        if len(indices) != len(logits):
            raise ValueError('DER++ indices and logits have different batch sizes.')

        for index, output in zip(indices, logits):
            index = int(index)
            if self._capture_epoch.get(index) == epoch and index not in self._next_logits:
                output = output.detach().float().cpu().clone()
                if output.ndim != 1 or not torch.isfinite(output).all():
                    raise RuntimeError('Cannot store invalid DER++ logits.')
                self._next_logits[index] = output

    def finish_task(self):
        """Commit the memory after every selected current example was observed."""
        if self._next_indices is None:
            raise RuntimeError('DER++ has no active task to finalize.')
        missing = set(self._next_indices).difference(self._next_logits)
        if missing:
            raise RuntimeError(f'DER++ failed to capture logits for {len(missing)} examples.')
        if set(self._next_logits) != set(self._next_indices):
            raise RuntimeError('DER++ logits and memory indices are inconsistent.')

        self.indices = self._next_indices
        self.logits = self._next_logits
        self._next_indices = None
        self._next_logits = None
        self._capture_epoch = None

    def replay_dataset(self, dataset, sampled_indices):
        return ReplayWithLogits(dataset, sampled_indices, self.logits)

    def loss(
        self,
        current_logits,
        current_targets,
        distillation_logits,
        stored_logits,
        replay_logits,
        replay_targets,
    ):
        """Return the total DER++ loss and its unweighted components."""
        if current_logits.ndim != 2 or distillation_logits.ndim != 2:
            raise ValueError('DER++ expects two-dimensional logits.')
        if distillation_logits.shape != stored_logits.shape:
            raise ValueError('Current and stored DER++ logits have different shapes.')

        current_loss = nn.functional.cross_entropy(current_logits, current_targets)
        distillation_loss = nn.functional.mse_loss(distillation_logits, stored_logits)
        replay_loss = nn.functional.cross_entropy(replay_logits, replay_targets)
        total = current_loss + self.alpha * distillation_loss + self.beta * replay_loss
        return total, current_loss, distillation_loss, replay_loss
