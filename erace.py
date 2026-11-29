"""Experience Replay with Asymmetric Cross-Entropy (ER-ACE)."""
import torch
from torch import nn


class ERACE(nn.Module):
    """Compute separate current-stream and replay cross-entropy losses."""

    def __init__(self):
        super().__init__()
        self.cross_entropy = nn.CrossEntropyLoss()

    def forward(
        self,
        current_logits,
        current_targets,
        replay_logits,
        replay_targets,
        current_start,
        current_end,
    ):
        """Return the two equally weighted components of the ER-ACE loss.

        Current examples compete only with classes in the current task. Replay
        examples compete with every class seen through the current task.
        """
        if not 0 <= current_start < current_end <= current_logits.shape[1]:
            raise ValueError('Invalid current-class range for ER-ACE.')
        if replay_logits.shape[1] < current_end:
            raise ValueError('Replay logits do not cover every seen class.')
        if current_targets.numel() == 0 or replay_targets.numel() == 0:
            raise ValueError('ER-ACE requires nonempty current and replay batches.')
        if torch.any((current_targets < current_start) | (current_targets >= current_end)):
            raise ValueError('Current targets fall outside the current-class range.')
        if torch.any((replay_targets < 0) | (replay_targets >= current_end)):
            raise ValueError('Replay targets fall outside the seen-class range.')

        current_classes = torch.unique(current_targets, sorted=True)
        current_loss = self.cross_entropy(
            current_logits.index_select(1, current_classes),
            torch.searchsorted(current_classes, current_targets),
        )
        replay_loss = self.cross_entropy(
            replay_logits[:, :current_end],
            replay_targets,
        )
        return current_loss, replay_loss
