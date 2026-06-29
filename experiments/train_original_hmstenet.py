import argparse
import csv
import json
import math
import sys
from datetime import datetime
from pathlib import Path

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from model.network import MutilModal
from model.seed_vig_hmstenet_dataset import (
    DEFAULT_SEED_VIG_ROOT,
    SeedVIGHMSTENetDataset,
)


def _safe_divide(numerator, denominator):
    if denominator == 0:
        return 0.0
    return numerator / denominator


def _classification_metrics(predictions, targets, num_classes=3):
    confusion = torch.zeros(num_classes, num_classes, dtype=torch.long)
    for target, prediction in zip(targets.tolist(), predictions.tolist()):
        confusion[int(target), int(prediction)] += 1

    total = int(confusion.sum().item())
    correct = int(torch.diag(confusion).sum().item())
    accuracy = _safe_divide(correct, total)

    row_totals = confusion.sum(dim=1).float()
    column_totals = confusion.sum(dim=0).float()
    expected_accuracy = 0.0
    if total > 0:
        expected_accuracy = float(torch.sum(row_totals * column_totals).item()) / float(total * total)
    cohen_kappa = 0.0 if expected_accuracy == 1.0 else _safe_divide(accuracy - expected_accuracy, 1.0 - expected_accuracy)

    precisions = []
    recalls = []
    f1_scores = []
    for class_index in range(num_classes):
        true_positive = int(confusion[class_index, class_index].item())
        false_positive = int(confusion[:, class_index].sum().item()) - true_positive
        false_negative = int(confusion[class_index, :].sum().item()) - true_positive
        precision = _safe_divide(true_positive, true_positive + false_positive)
        recall = _safe_divide(true_positive, true_positive + false_negative)
        f1 = _safe_divide(2.0 * precision * recall, precision + recall)
        precisions.append(precision)
        recalls.append(recall)
        f1_scores.append(f1)

    metrics = {
        "accuracy": accuracy,
        "macro_f1": sum(f1_scores) / num_classes,
        "balanced_accuracy": sum(recalls) / num_classes,
        "cohen_kappa": cohen_kappa,
        "confusion_matrix": confusion.tolist(),
    }
    for class_index in range(num_classes):
        metrics[f"class_{class_index}_precision"] = precisions[class_index]
        metrics[f"class_{class_index}_recall"] = recalls[class_index]
        metrics[f"class_{class_index}_f1"] = f1_scores[class_index]
    return metrics


def _regression_metrics(predictions, targets):
    errors = predictions - targets
    mae = torch.mean(torch.abs(errors)).item()
    rmse = math.sqrt(torch.mean(errors * errors).item())
    centered_predictions = predictions - predictions.mean()
    centered_targets = targets - targets.mean()
    denominator = torch.linalg.vector_norm(centered_predictions) * torch.linalg.vector_norm(centered_targets)
    pearson = 0.0
    if denominator.item() != 0.0:
        pearson = torch.sum(centered_predictions * centered_targets).item() / denominator.item()
    return {"mae": mae, "rmse": rmse, "pearson": pearson}


def _move_batch_to_device(batch, device):
    moved = {}
    for key, value in batch.items():
        moved[key] = value.to(device) if torch.is_tensor(value) else value
    return moved


def _make_run_dir(run_dir):
    if run_dir is None:
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        run_dir = PROJECT_ROOT / "runs" / f"hmstenet_original_{timestamp}"
    run_dir = Path(run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    return run_dir


def _write_epoch_logs(run_dir, row, write_header):
    csv_path = run_dir / "metrics.csv"
    jsonl_path = run_dir / "metrics.jsonl"
    fieldnames = list(row.keys())
    with csv_path.open("a", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        if write_header:
            writer.writeheader()
        writer.writerow(row)
    with jsonl_path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(row, ensure_ascii=False) + "\n")


def _create_tensorboard_writer(run_dir, enabled):
    if not enabled:
        return None
    try:
        from torch.utils.tensorboard import SummaryWriter
    except ImportError as exc:
        raise ImportError("TensorBoard logging requires tensorboard in the active environment.") from exc
    return SummaryWriter(log_dir=str(run_dir))


def _evaluate(model, loader, device, max_batches=None):
    was_training = model.training
    model.eval()
    total_loss = 0.0
    predictions = []
    targets = []
    perclos_targets = []
    steps = 0
    with torch.no_grad():
        for batch in loader:
            batch = _move_batch_to_device(batch, device)
            logits = model(batch["eeg"], batch["eog"])
            loss = F.cross_entropy(logits, batch["label"])
            total_loss += float(loss.detach().cpu())
            predictions.append(logits.argmax(dim=1).detach().cpu())
            targets.append(batch["label"].detach().cpu())
            perclos_targets.append(batch["perclos"].detach().cpu())
            steps += 1
            if max_batches is not None and steps >= max_batches:
                break
    if was_training:
        model.train()
    if steps == 0:
        raise RuntimeError("evaluation produced no batches")

    class_predictions = torch.cat(predictions)
    class_targets = torch.cat(targets)
    perclos = torch.cat(perclos_targets).float()
    classification = _classification_metrics(class_predictions, class_targets)
    regression = _regression_metrics(class_predictions.float() / 2.0, perclos)
    return {
        "test_loss": total_loss / steps,
        "test_accuracy": classification["accuracy"],
        "test_macro_f1": classification["macro_f1"],
        "test_balanced_accuracy": classification["balanced_accuracy"],
        "test_cohen_kappa": classification["cohen_kappa"],
        "test_class_0_precision": classification["class_0_precision"],
        "test_class_0_recall": classification["class_0_recall"],
        "test_class_0_f1": classification["class_0_f1"],
        "test_class_1_precision": classification["class_1_precision"],
        "test_class_1_recall": classification["class_1_recall"],
        "test_class_1_f1": classification["class_1_f1"],
        "test_class_2_precision": classification["class_2_precision"],
        "test_class_2_recall": classification["class_2_recall"],
        "test_class_2_f1": classification["class_2_f1"],
        "test_mae": regression["mae"],
        "test_rmse": regression["rmse"],
        "test_pearson": regression["pearson"],
        "test_confusion_matrix": json.dumps(classification["confusion_matrix"]),
        "test_steps": steps,
    }


def run_training(
    data_root=DEFAULT_SEED_VIG_ROOT,
    epochs=20,
    batch_size=16,
    learning_rate=1e-3,
    seed=0,
    device="cpu",
    max_batches=None,
    eval_max_batches=None,
    split="train",
    eval_split="test",
    split_strategy="within_experiment_5fold",
    fold=0,
    sequence_length=8,
    run_dir=None,
    tensorboard=False,
    early_stopping_patience=None,
    early_stopping_min_delta=0.0,
):
    torch.manual_seed(seed)
    if device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested, but torch.cuda.is_available() is False.")
    device = torch.device(device)
    run_dir = _make_run_dir(run_dir)
    writer = _create_tensorboard_writer(run_dir, tensorboard)

    train_dataset = SeedVIGHMSTENetDataset(
        data_root,
        split=split,
        fold=fold,
        sequence_length=sequence_length,
        split_strategy=split_strategy,
    )
    eval_dataset = SeedVIGHMSTENetDataset(
        data_root,
        split=eval_split,
        fold=fold,
        sequence_length=sequence_length,
        split_strategy=split_strategy,
    )
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    eval_loader = DataLoader(eval_dataset, batch_size=batch_size, shuffle=False)

    model = MutilModal(num_classes=3).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate)
    best_loss = None
    best_epoch = None
    best_model_path = run_dir / "best_model.pt"
    epochs_without_improvement = 0
    stopped_early = False
    total_steps = 0
    last_metrics = None

    for epoch in range(epochs):
        model.train()
        total_loss = 0.0
        epoch_steps = 0
        for batch in train_loader:
            batch = _move_batch_to_device(batch, device)
            logits = model(batch["eeg"], batch["eog"])
            loss = F.cross_entropy(logits, batch["label"])
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            total_loss += float(loss.detach().cpu())
            epoch_steps += 1
            total_steps += 1
            if max_batches is not None and epoch_steps >= max_batches:
                break
        if epoch_steps == 0:
            raise RuntimeError("training produced no batches")

        train_loss = total_loss / epoch_steps
        eval_metrics = _evaluate(model, eval_loader, device, max_batches=eval_max_batches)
        monitor_loss = eval_metrics["test_loss"]
        if best_loss is None or monitor_loss < best_loss - early_stopping_min_delta:
            best_loss = monitor_loss
            best_epoch = epoch + 1
            epochs_without_improvement = 0
            improved = True
            torch.save(
                {
                    "epoch": best_epoch,
                    "monitor_loss": best_loss,
                    "model_state_dict": model.state_dict(),
                    "optimizer_state_dict": optimizer.state_dict(),
                    "metrics": eval_metrics,
                },
                best_model_path,
            )
        else:
            epochs_without_improvement += 1
            improved = False

        if early_stopping_patience is not None and epochs_without_improvement > early_stopping_patience:
            stopped_early = True

        row = {
            "epoch": epoch + 1,
            "loss": train_loss,
            "learning_rate": optimizer.param_groups[0]["lr"],
            "steps": epoch_steps,
            "best_loss": best_loss,
            "best_epoch": best_epoch,
            "improved": improved,
            "stopped_early": stopped_early,
            "fold": fold,
            "split_strategy": split_strategy,
            "sequence_length": sequence_length,
            "model": "original_hmstenet_repaired",
        }
        row.update(eval_metrics)
        _write_epoch_logs(run_dir, row, write_header=(epoch == 0))
        if writer is not None:
            writer.add_scalar("Loss/train", train_loss, epoch + 1)
            writer.add_scalar("Loss/test", eval_metrics["test_loss"], epoch + 1)
            writer.add_scalar("Test/accuracy", eval_metrics["test_accuracy"], epoch + 1)
            writer.add_scalar("Test/macro_f1", eval_metrics["test_macro_f1"], epoch + 1)
            writer.flush()
        last_metrics = row
        if stopped_early:
            break

    if writer is not None:
        writer.close()
    if best_model_path.exists():
        try:
            checkpoint = torch.load(best_model_path, map_location=device, weights_only=False)
        except TypeError:
            checkpoint = torch.load(best_model_path, map_location=device)
        model.load_state_dict(checkpoint["model_state_dict"])
        best_metrics = _evaluate(model, eval_loader, device, max_batches=eval_max_batches)
        last_metrics.update(best_metrics)
        best_epoch = int(checkpoint["epoch"])

    last_metrics.update(
        {
            "epochs_ran": epoch + 1,
            "total_steps": total_steps,
            "best_loss": best_loss,
            "best_epoch": best_epoch,
            "best_model_path": str(best_model_path),
            "stopped_early": stopped_early,
            "run_dir": str(run_dir),
        }
    )
    return last_metrics


def main():
    parser = argparse.ArgumentParser(description="Reproduce repaired original HMS-TENet on SEED-VIG.")
    parser.add_argument("--data-root", default=str(DEFAULT_SEED_VIG_ROOT))
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--max-batches", type=int, default=None)
    parser.add_argument("--eval-max-batches", type=int, default=None)
    parser.add_argument("--split", choices=("all", "train", "test"), default="train")
    parser.add_argument("--eval-split", choices=("all", "train", "test"), default="test")
    parser.add_argument(
        "--split-strategy",
        choices=("within_experiment_5fold", "group_subject"),
        default="within_experiment_5fold",
    )
    parser.add_argument("--fold", type=int, default=0)
    parser.add_argument("--sequence-length", type=int, default=8)
    parser.add_argument("--run-dir", default=None)
    parser.add_argument("--tensorboard", action="store_true")
    parser.add_argument("--early-stopping-patience", type=int, default=None)
    parser.add_argument("--early-stopping-min-delta", type=float, default=0.0)
    args = parser.parse_args()

    metrics = run_training(
        data_root=args.data_root,
        epochs=args.epochs,
        batch_size=args.batch_size,
        learning_rate=args.learning_rate,
        seed=args.seed,
        device=args.device,
        max_batches=args.max_batches,
        eval_max_batches=args.eval_max_batches,
        split=args.split,
        eval_split=args.eval_split,
        split_strategy=args.split_strategy,
        fold=args.fold,
        sequence_length=args.sequence_length,
        run_dir=args.run_dir,
        tensorboard=args.tensorboard,
        early_stopping_patience=args.early_stopping_patience,
        early_stopping_min_delta=args.early_stopping_min_delta,
    )
    for name, value in metrics.items():
        if isinstance(value, bool):
            print(f"{name}: {value}")
        elif isinstance(value, (int, float)):
            print(f"{name}: {value:.6f}")
        else:
            print(f"{name}: {value}")


if __name__ == "__main__":
    main()
