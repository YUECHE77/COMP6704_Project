import argparse
import random
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torchvision import datasets, transforms

from train import CLASSES_PER_TASK, NUM_TASKS, evaluate, make_model


def set_deterministic(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False


def format_results(accuracies, mean_accuracy, mean_loss):
    lines = [
        f'Eval on Task {task}: Test Acc. = {accuracy}%'
        for task, accuracy in enumerate(accuracies, start=1)
    ]
    lines.append(f'* Accuracies averaged across all tasks: {mean_accuracy}%')
    lines.append(f'* Averaged test loss: {mean_loss:.3f}')
    return '\n'.join(lines) + '\n'


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--model-path', required=True)
    parser.add_argument('--seed', type=int, default=11)
    parser.add_argument('--data-root', required=True)
    parser.add_argument('--output', required=True, help='Path of the result text file.')
    args = parser.parse_args()

    if not torch.cuda.is_available():
        raise RuntimeError('CUDA is required to reproduce the original evaluation.')

    set_deterministic(args.seed)

    checkpoint = torch.load(args.model_path, map_location='cpu')
    if not isinstance(checkpoint, dict) or 'model_state_dict' not in checkpoint:
        raise RuntimeError('The model file is not a checkpoint produced by train.py.')
    if checkpoint.get('num_tasks') != NUM_TASKS:
        raise RuntimeError('The checkpoint does not contain the expected number of tasks.')
    if checkpoint.get('classes_per_task') != CLASSES_PER_TASK:
        raise RuntimeError('The checkpoint does not use the expected classes per task.')
    if checkpoint.get('num_classes') != 100:
        raise RuntimeError('The checkpoint does not contain a 100-class model.')
    if checkpoint.get('seed') != args.seed:
        raise RuntimeError(
            f"Checkpoint seed {checkpoint.get('seed')} does not match --seed {args.seed}."
        )

    model = make_model()
    model.load_state_dict(checkpoint['model_state_dict'], strict=True)

    mean = (.5071, .4867, .4408)
    std = (.2675, .2565, .2761)
    clean = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(mean, std),
    ])
    test_dataset = datasets.CIFAR100(
        args.data_root, train=False, transform=clean, download=True,
    )
    if len(test_dataset) != 10000:
        raise RuntimeError('The CIFAR-100 test set does not have 10,000 examples.')

    criterion = nn.CrossEntropyLoss()
    accuracies, mean_accuracy, mean_loss = evaluate(
        model, test_dataset, NUM_TASKS, criterion,
    )
    results = format_results(accuracies, mean_accuracy, mean_loss)

    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(results, encoding='utf-8')
    print(results, end='')


if __name__ == '__main__':
    main()
