import argparse
import copy
import random
from functools import partial
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, models, transforms

from agem import AGEM
from derpp import DERPP, IndexedSubset
from erace import ERACE
from ewc import EWC, estimate_fisher
from replay import make_buffer

CLASSES_PER_TASK = 5
NUM_TASKS = 20
TOTAL_BATCH_SIZE = 512
STREAM_BATCH_SIZE = TOTAL_BATCH_SIZE // 2
NUM_WORKERS = 16
MEMORY_CAPACITY = 2000


def make_model():
    model = models.resnet18(
        weights=None,
        num_classes=100,
        norm_layer=partial(nn.BatchNorm2d, track_running_stats=False),
    )
    model.conv1 = nn.Conv2d(3, 64, 3, stride=1, padding=1, bias=False)

    nn.init.kaiming_normal_(model.conv1.weight, mode='fan_out', nonlinearity='relu')
    model.maxpool = nn.Identity()
    return model.cuda()


def evaluate(model, test_dataset, seen_tasks, criterion):
    """Evaluate each learned task separately over all classes seen so far."""
    model.eval()
    labels = np.asarray(test_dataset.targets)
    accuracies = []
    total_correct = 0
    total_examples = 0
    total_loss = 0.

    with torch.no_grad():
        for task in range(seen_tasks):
            start = task * CLASSES_PER_TASK
            end = (task + 1) * CLASSES_PER_TASK
            indices = np.flatnonzero((labels >= start) & (labels < end))
            loader = DataLoader(
                Subset(test_dataset, indices.tolist()),
                batch_size=TOTAL_BATCH_SIZE,
                shuffle=False,
                num_workers=NUM_WORKERS,
                pin_memory=True,
            )

            task_correct = 0
            task_examples = 0
            for images, targets in loader:
                images = images.cuda(non_blocking=True)
                targets = targets.cuda(non_blocking=True)
                logits = model(images)[:, :seen_tasks * CLASSES_PER_TASK]
                loss = criterion(logits, targets)

                task_correct += (logits.argmax(1) == targets).sum().item()
                task_examples += len(targets)
                total_loss += loss.item() * len(targets)

            assert task_examples == 500
            accuracies.append(100 * task_correct / task_examples)
            total_correct += task_correct
            total_examples += task_examples

    return accuracies, 100 * total_correct / total_examples, total_loss / total_examples


def append_results(path, task, accuracies, mean_accuracy, mean_loss):
    with path.open('a', encoding='utf-8') as file:
        file.write(f'----- Finished training for Task {task + 1} -----\n')
        for index, accuracy in enumerate(accuracies):
            file.write(f'Eval on Task {index + 1}: Test Acc. = {accuracy}%\n')
        file.write(f'* Accuracies averaged across all tasks: {mean_accuracy}%\n')
        file.write(f'* Averaged test loss: {mean_loss:.3f}\n\n')


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        '--method', choices=['vanilla', 'replay', 'erace', 'derpp', 'agem', 'ewc'],
        required=True,
    )
    parser.add_argument('--seed', type=int, default=11)
    parser.add_argument('--ewc-lambda', type=float, default=0.)
    parser.add_argument('--derpp-alpha', type=float, default=0.5)
    parser.add_argument('--derpp-beta', type=float, default=0.5)
    parser.add_argument('--epoch', type=int, default=20)
    parser.add_argument('--learning-rate', type=float, default=0.1)
    parser.add_argument('--data-root', required=True)
    parser.add_argument('--output', required=True, help='Path of the result text file.')
    parser.add_argument('--save-path', help='Optional path for saving the trained model.')
    args = parser.parse_args()

    if (args.method == 'ewc') != (args.ewc_lambda > 0):
        parser.error('--ewc-lambda must be positive exactly when --method ewc is selected.')
    if args.method == 'derpp' and (args.derpp_alpha <= 0 or args.derpp_beta <= 0):
        parser.error('--derpp-alpha and --derpp-beta must be positive.')

    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text('', encoding='utf-8')

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False

    mean = (.5071, .4867, .4408)
    std = (.2675, .2565, .2761)
    augmentation = transforms.Compose([
        transforms.RandomCrop(32, padding=4),
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(),
        transforms.Normalize(mean, std),
    ])
    clean = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(mean, std),
    ])

    train_dataset = datasets.CIFAR100(
        args.data_root, train=True, transform=augmentation, download=True,
    )
    test_dataset = datasets.CIFAR100(
        args.data_root, train=False, transform=clean, download=True,
    )
    fisher_dataset = None
    if args.method == 'ewc':
        fisher_dataset = copy.copy(train_dataset)
        fisher_dataset.transform = clean
    labels = np.asarray(train_dataset.targets)

    assert len(train_dataset) == 50000 and len(test_dataset) == 10000

    print('Initializing the model.')
    model = make_model()
    print('Finished Model Initialization.')
    ewc = EWC() if args.method == 'ewc' else None
    agem = AGEM(model) if args.method == 'agem' else None
    erace = ERACE() if args.method == 'erace' else None
    derpp = DERPP(
        args.derpp_alpha, args.derpp_beta, capacity=MEMORY_CAPACITY,
    ) if args.method == 'derpp' else None
    buffer = np.array([], dtype=int)

    for task in range(NUM_TASKS):
        start = task * CLASSES_PER_TASK
        end = (task + 1) * CLASSES_PER_TASK
        current = np.flatnonzero((labels >= start) & (labels < end))
        if args.method == 'derpp':
            derpp.start_task(current, labels, args.seed, args.epoch)
            primary_dataset = IndexedSubset(train_dataset, current.tolist())
        else:
            primary_dataset = Subset(train_dataset, current.tolist())
        primary_loader = DataLoader(
            primary_dataset,
            batch_size=STREAM_BATCH_SIZE,
            shuffle=True,
            num_workers=NUM_WORKERS,
            pin_memory=True,
            persistent_workers=NUM_WORKERS > 0,
            generator=torch.Generator().manual_seed(args.seed + task),
        )

        uses_memory = args.method in {'replay', 'agem'} and task > 0
        if args.method == 'erace':
            task_buffer = make_buffer(
                buffer, current, labels, args.seed, capacity=MEMORY_CAPACITY,
            )
            if len(task_buffer) != MEMORY_CAPACITY:
                raise RuntimeError('ER-ACE memory does not have the expected capacity.')
            if not np.array_equal(np.unique(labels[task_buffer]), np.arange(end)):
                raise RuntimeError('ER-ACE memory does not cover every seen class.')
            auxiliary_pool = current if task == 0 else task_buffer
        elif args.method == 'derpp':
            task_buffer = None
            auxiliary_pool = current if task == 0 else derpp.indices
            if task > 0:
                if len(derpp.indices) != MEMORY_CAPACITY:
                    raise RuntimeError('DER++ memory does not have the expected capacity.')
                if not np.all(labels[derpp.indices] < start):
                    raise RuntimeError('DER++ memory contains current or future task examples.')
        else:
            task_buffer = None
            auxiliary_pool = buffer if uses_memory else current
        if uses_memory:
            if len(buffer) != MEMORY_CAPACITY:
                raise RuntimeError('Episodic memory does not have the expected capacity.')
            if not np.all(labels[buffer] < start):
                raise RuntimeError('Episodic memory contains current or future task examples.')
        optimizer = torch.optim.SGD(model.parameters(), lr=args.learning_rate)
        criterion = nn.CrossEntropyLoss()

        for epoch in range(args.epoch):
            if args.method == 'derpp' and task > 0:
                if len(current) % 2:
                    raise RuntimeError('DER++ requires an even number of current examples.')
                replay_examples = len(current) // 2
                sampled = np.random.default_rng(
                    args.seed + 100000 + task * args.epoch + epoch
                ).choice(auxiliary_pool, size=replay_examples, replace=True)
                auxiliary_loader = DataLoader(
                    derpp.replay_dataset(train_dataset, sampled),
                    batch_size=STREAM_BATCH_SIZE // 2,
                    shuffle=False,
                    num_workers=NUM_WORKERS,
                    pin_memory=True,
                    generator=torch.Generator().manual_seed(
                        args.seed + 200000 + task * args.epoch + epoch
                    ),
                )
                label_sampled = np.random.default_rng(
                    args.seed + 400000 + task * args.epoch + epoch
                ).choice(auxiliary_pool, size=replay_examples, replace=True)
                label_loader = DataLoader(
                    Subset(train_dataset, label_sampled.tolist()),
                    batch_size=STREAM_BATCH_SIZE // 2,
                    shuffle=False,
                    num_workers=NUM_WORKERS,
                    pin_memory=True,
                    generator=torch.Generator().manual_seed(
                        args.seed + 500000 + task * args.epoch + epoch
                    ),
                )
                label_iterator = iter(label_loader)
            else:
                sampled = np.random.default_rng(
                    args.seed + 100000 + task * args.epoch + epoch
                ).choice(auxiliary_pool, size=len(current), replace=True)
                auxiliary_loader = DataLoader(
                    Subset(train_dataset, sampled.tolist()),
                    batch_size=STREAM_BATCH_SIZE,
                    shuffle=False,
                    num_workers=NUM_WORKERS,
                    pin_memory=True,
                    generator=torch.Generator().manual_seed(
                        args.seed + 200000 + task * args.epoch + epoch
                    ),
                )
                label_loader = None
                label_iterator = None
            if len(primary_loader) != len(auxiliary_loader):
                raise RuntimeError('Primary and auxiliary streams have different lengths.')
            if label_loader is not None and len(primary_loader) != len(label_loader):
                raise RuntimeError('DER++ replay streams have different lengths.')

            model.train()
            epoch_loss = 0.
            epoch_correct = 0
            epoch_examples = 0

            for primary_batch, auxiliary_batch in zip(primary_loader, auxiliary_loader):
                if args.method == 'derpp':
                    images, targets, primary_indices = primary_batch
                else:
                    images, targets = primary_batch

                if args.method == 'derpp' and task > 0:
                    aux_images, aux_targets, stored_logits = auxiliary_batch
                else:
                    aux_images, aux_targets = auxiliary_batch
                if args.method == 'agem':
                    if uses_memory:
                        aux_images = aux_images.cuda(non_blocking=True)
                        aux_targets = aux_targets.cuda(non_blocking=True)

                        optimizer.zero_grad(set_to_none=True)
                        reference_logits = model(aux_images)[:, :end]
                        reference_loss = criterion(reference_logits, aux_targets)
                        if not torch.isfinite(reference_loss):
                            raise RuntimeError(
                                f'Nonfinite A-GEM reference loss at task {task + 1}, '
                                f'epoch {epoch + 1}.'
                            )
                        reference_loss.backward()
                        reference_gradients = agem.capture_reference_gradients()
                    else:
                        # With no past task, A-GEM must reduce to the same
                        # current-task update and total batch size as vanilla.
                        images = torch.cat([images, aux_images])
                        targets = torch.cat([targets, aux_targets])

                    images = images.cuda(non_blocking=True)
                    targets = targets.cuda(non_blocking=True)
                    optimizer.zero_grad(set_to_none=True)
                    logits = model(images)[:, :end]
                    loss = criterion(logits, targets)
                    if not torch.isfinite(loss):
                        raise RuntimeError(
                            f'Nonfinite loss at task {task + 1}, epoch {epoch + 1}.'
                        )
                    loss.backward()
                    if uses_memory:
                        agem.project(reference_gradients)
                elif args.method == 'derpp':
                    current_batch_size = len(targets)
                    if task == 0:
                        images = torch.cat([images, aux_images]).cuda(non_blocking=True)
                        targets = torch.cat([targets, aux_targets]).cuda(non_blocking=True)

                        optimizer.zero_grad(set_to_none=True)
                        all_logits = model(images)
                        logits = all_logits[:, :end]
                        loss = criterion(logits, targets)
                        derpp.capture(
                            primary_indices, all_logits[:current_batch_size], epoch,
                        )
                    else:
                        label_images, label_targets = next(label_iterator)
                        label_batch_size = len(label_targets)
                        if len(aux_targets) != label_batch_size or (
                            current_batch_size != 2 * label_batch_size
                        ):
                            raise RuntimeError('DER++ batch proportions are inconsistent.')
                        images = images.cuda(non_blocking=True)
                        aux_images = aux_images.cuda(non_blocking=True)
                        label_images = label_images.cuda(non_blocking=True)
                        current_targets = targets.cuda(non_blocking=True)
                        label_targets = label_targets.cuda(non_blocking=True)
                        stored_logits = stored_logits.cuda(non_blocking=True)

                        optimizer.zero_grad(set_to_none=True)
                        current_all_logits = model(images)
                        distillation_logits = model(aux_images)
                        replay_all_logits = model(label_images)
                        current_logits = current_all_logits[:, :end]
                        replay_logits = replay_all_logits[:, :end]
                        loss, current_loss, distillation_loss, replay_loss = derpp.loss(
                            current_logits,
                            current_targets,
                            distillation_logits,
                            stored_logits,
                            replay_logits,
                            label_targets,
                        )
                        derpp.capture(primary_indices, current_all_logits, epoch)

                    if not torch.isfinite(loss):
                        raise RuntimeError(
                            f'Nonfinite DER++ loss at task {task + 1}, '
                            f'epoch {epoch + 1}.'
                        )
                    loss.backward()
                elif args.method == 'erace' and task > 0:
                    current_batch_size = len(targets)
                    replay_batch_size = len(aux_targets)
                    images = torch.cat([images, aux_images]).cuda(non_blocking=True)
                    current_targets = targets.cuda(non_blocking=True)
                    replay_targets = aux_targets.cuda(non_blocking=True)

                    optimizer.zero_grad(set_to_none=True)
                    all_logits = model(images)
                    current_logits = all_logits[:current_batch_size]
                    replay_logits = all_logits[current_batch_size:]
                    current_loss, replay_loss = erace(
                        current_logits,
                        current_targets,
                        replay_logits,
                        replay_targets,
                        start,
                        end,
                    )
                    loss = current_loss + replay_loss

                    if not torch.isfinite(loss):
                        raise RuntimeError(
                            f'Nonfinite ER-ACE loss at task {task + 1}, '
                            f'epoch {epoch + 1}.'
                        )
                    loss.backward()
                else:
                    images = torch.cat([images, aux_images]).cuda(non_blocking=True)
                    targets = torch.cat([targets, aux_targets]).cuda(non_blocking=True)

                    optimizer.zero_grad(set_to_none=True)
                    logits = model(images)[:, :end]
                    classification_loss = criterion(logits, targets)
                    if args.method == 'ewc':
                        loss = classification_loss + args.ewc_lambda * ewc.penalty(model)
                    else:
                        loss = classification_loss

                    if not torch.isfinite(loss):
                        raise RuntimeError(
                            f'Nonfinite loss at task {task + 1}, epoch {epoch + 1}.'
                        )
                    loss.backward()

                optimizer.step()

                if args.method == 'derpp' and task > 0:
                    logged_examples = current_batch_size + label_batch_size
                    epoch_loss += loss.item() * logged_examples
                    epoch_correct += (
                        current_logits.argmax(1) == current_targets
                    ).sum().item()
                    epoch_correct += (
                        replay_logits.argmax(1) == label_targets
                    ).sum().item()
                    epoch_examples += logged_examples
                elif args.method == 'erace' and task > 0:
                    epoch_loss += current_loss.item() * current_batch_size
                    epoch_loss += replay_loss.item() * replay_batch_size
                    epoch_correct += (
                        current_logits[:, start:end].argmax(1) + start == current_targets
                    ).sum().item()
                    epoch_correct += (
                        replay_logits[:, :end].argmax(1) == replay_targets
                    ).sum().item()
                    epoch_examples += current_batch_size + replay_batch_size
                else:
                    epoch_loss += loss.item() * len(targets)
                    epoch_correct += (logits.argmax(1) == targets).sum().item()
                    epoch_examples += len(targets)

            print(
                f'Task {task + 1:02d}/{NUM_TASKS}, '
                f'Epoch {epoch + 1:02d}/{args.epoch}: '
                f'loss={epoch_loss / epoch_examples:.4f}, '
                f'accuracy={100 * epoch_correct / epoch_examples:.2f}%',
                flush=True,
            )

        if args.method in {'replay', 'agem'}:
            buffer = make_buffer(buffer, current, labels, args.seed, capacity=MEMORY_CAPACITY)
        elif args.method == 'erace':
            buffer = task_buffer
        elif args.method == 'derpp':
            derpp.finish_task()

        accuracies, mean_accuracy, mean_loss = evaluate(model, test_dataset, task + 1, criterion)
        append_results(output, task, accuracies, mean_accuracy, mean_loss)
        print(f'Finished Task {task + 1:02d}: mean test accuracy={mean_accuracy:.2f}%', flush=True)

        if args.method == 'ewc' and task < NUM_TASKS - 1:
            model.zero_grad(set_to_none=True)
            fisher, _ = estimate_fisher(
                model,
                fisher_dataset,
                current,
                end,
                args.seed + 300000 + task,
            )
            ewc.consolidate(model, fisher)

    if args.save_path is not None:
        save_path = Path(args.save_path)
        save_path.parent.mkdir(parents=True, exist_ok=True)
        torch.save({
            'model_state_dict': model.state_dict(),
            'seed': args.seed,
            'method': args.method,
            'epoch': args.epoch,
            'learning_rate': args.learning_rate,
            'num_tasks': NUM_TASKS,
            'classes_per_task': CLASSES_PER_TASK,
            'num_classes': 100,
        }, save_path)


if __name__ == '__main__':
    main()
