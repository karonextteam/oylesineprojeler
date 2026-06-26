"""
Eğitim Scripti
Bu modül, PointNet multi-task modelinin eğitimini daha stabil şekilde gerçekleştirir.

İyileştirmeler:
- Daha düşük öğrenme oranı
- Weight decay
- Kusur loss ağırlığı
- Gradient clipping
- ReduceLROnPlateau scheduler
- Early stopping
- En iyi modeli kusur doğruluğuna göre kaydetme
- Eğitim geçmişini CSV olarak kaydetme
"""

from __future__ import annotations

import argparse
import csv
import os
import sys
import time
from typing import Tuple

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from tqdm import tqdm

sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from pointnet_model import PointNetMultiTask, feature_transform_regularizer
from synthetic_dataset import create_dataloaders
from utils import (
    calculate_accuracy,
    create_output_directories,
    plot_training_curves,
    save_checkpoint,
    set_seed,
)


def train_epoch(
    model: nn.Module,
    train_loader: DataLoader,
    optimizer: optim.Optimizer,
    criterion: nn.CrossEntropyLoss,
    device: torch.device,
    feature_transform: bool = True,
    lambda_reg: float = 0.001,
    defect_weight: float = 1.5,
    grad_clip: float = 1.0,
) -> Tuple[float, float, float, float, float]:
    """Bir epoch boyunca eğitim yapar."""
    model.train()

    total_loss = 0.0
    total_object_loss = 0.0
    total_defect_loss = 0.0
    total_object_correct = 0
    total_defect_correct = 0
    total_samples = 0

    pbar = tqdm(train_loader, desc="Eğitim", leave=False)

    for batch in pbar:
        points = batch["points"].to(device, non_blocking=True)
        object_labels = batch["object_class"].long().view(-1).to(device, non_blocking=True)
        defect_labels = batch["defect_status"].long().view(-1).to(device, non_blocking=True)

        optimizer.zero_grad(set_to_none=True)
        outputs = model(points)

        object_loss = criterion(outputs["object_logits"], object_labels)
        defect_loss = criterion(outputs["defect_logits"], defect_labels)

        reg_loss = torch.tensor(0.0, device=device)
        if feature_transform and outputs.get("feature_transform") is not None:
            reg_loss = feature_transform_regularizer(outputs["feature_transform"])

        total_loss_batch = object_loss + defect_weight * defect_loss + lambda_reg * reg_loss
        total_loss_batch.backward()

        if grad_clip is not None and grad_clip > 0:
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=grad_clip)

        optimizer.step()

        batch_size = points.size(0)
        object_acc = calculate_accuracy(outputs["object_logits"], object_labels)
        defect_acc = calculate_accuracy(outputs["defect_logits"], defect_labels)

        total_loss += total_loss_batch.item()
        total_object_loss += object_loss.item()
        total_defect_loss += defect_loss.item()
        total_object_correct += int(object_acc * batch_size)
        total_defect_correct += int(defect_acc * batch_size)
        total_samples += batch_size

        pbar.set_postfix(
            {
                "loss": f"{total_loss_batch.item():.4f}",
                "obj_acc": f"{object_acc:.4f}",
                "def_acc": f"{defect_acc:.4f}",
            }
        )

    n_batches = max(len(train_loader), 1)
    return (
        total_loss / n_batches,
        total_object_loss / n_batches,
        total_defect_loss / n_batches,
        total_object_correct / max(total_samples, 1),
        total_defect_correct / max(total_samples, 1),
    )


def validate(
    model: nn.Module,
    val_loader: DataLoader,
    criterion: nn.CrossEntropyLoss,
    device: torch.device,
    defect_weight: float = 1.5,
) -> Tuple[float, float, float, float, float]:
    """Doğrulama seti üzerinde değerlendirme yapar."""
    model.eval()

    total_loss = 0.0
    total_object_loss = 0.0
    total_defect_loss = 0.0
    total_object_correct = 0
    total_defect_correct = 0
    total_samples = 0

    with torch.no_grad():
        pbar = tqdm(val_loader, desc="Doğrulama", leave=False)
        for batch in pbar:
            points = batch["points"].to(device, non_blocking=True)
            object_labels = batch["object_class"].long().view(-1).to(device, non_blocking=True)
            defect_labels = batch["defect_status"].long().view(-1).to(device, non_blocking=True)

            outputs = model(points)
            object_loss = criterion(outputs["object_logits"], object_labels)
            defect_loss = criterion(outputs["defect_logits"], defect_labels)
            total_loss_batch = object_loss + defect_weight * defect_loss

            batch_size = points.size(0)
            object_acc = calculate_accuracy(outputs["object_logits"], object_labels)
            defect_acc = calculate_accuracy(outputs["defect_logits"], defect_labels)

            total_loss += total_loss_batch.item()
            total_object_loss += object_loss.item()
            total_defect_loss += defect_loss.item()
            total_object_correct += int(object_acc * batch_size)
            total_defect_correct += int(defect_acc * batch_size)
            total_samples += batch_size

            pbar.set_postfix(
                {
                    "loss": f"{total_loss_batch.item():.4f}",
                    "obj_acc": f"{object_acc:.4f}",
                    "def_acc": f"{defect_acc:.4f}",
                }
            )

    n_batches = max(len(val_loader), 1)
    return (
        total_loss / n_batches,
        total_object_loss / n_batches,
        total_defect_loss / n_batches,
        total_object_correct / max(total_samples, 1),
        total_defect_correct / max(total_samples, 1),
    )


def save_training_history_csv(history: dict, save_path: str) -> None:
    """Eğitim geçmişini CSV dosyası olarak kaydeder."""
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    keys = list(history.keys())
    num_rows = len(history[keys[0]]) if keys else 0

    with open(save_path, mode="w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(keys)
        for i in range(num_rows):
            writer.writerow([history[key][i] for key in keys])

    print(f"Eğitim geçmişi CSV olarak kaydedildi: {save_path}")


def main() -> None:
    parser = argparse.ArgumentParser(description="PointNet Multi-Task Eğitimi")

    parser.add_argument("--epochs", type=int, default=60, help="Epoch sayısı (varsayılan: 60)")
    parser.add_argument("--batch-size", type=int, default=32, help="Batch boyutu (varsayılan: 32)")
    parser.add_argument("--lr", type=float, default=0.0003, help="Öğrenme oranı (varsayılan: 0.0003)")
    parser.add_argument("--weight-decay", type=float, default=0.0001, help="Weight decay (varsayılan: 0.0001)")
    parser.add_argument("--defect-weight", type=float, default=1.5, help="Kusur loss ağırlığı (varsayılan: 1.5)")
    parser.add_argument("--patience", type=int, default=12, help="Early stopping patience (varsayılan: 12)")
    parser.add_argument("--grad-clip", type=float, default=1.0, help="Gradient clipping (varsayılan: 1.0)")
    parser.add_argument("--dropout", type=float, default=0.4, help="Dropout oranı (varsayılan: 0.4)")

    parser.add_argument("--num-train", type=int, default=12000, help="Eğitim örnek sayısı (varsayılan: 12000)")
    parser.add_argument("--num-val", type=int, default=4000, help="Doğrulama örnek sayısı (varsayılan: 4000)")
    parser.add_argument("--num-test", type=int, default=3000, help="Test örnek sayısı (varsayılan: 3000)")
    parser.add_argument("--num-points", type=int, default=1024, help="Nokta sayısı (varsayılan: 1024)")
    parser.add_argument("--seed", type=int, default=42, help="Rastgele tohum (varsayılan: 42)")

    parser.add_argument("--feature-transform", action="store_true", help="Özellik dönüşümü kullan")
    parser.add_argument("--lambda-reg", type=float, default=0.001, help="Feature transform düzenlileştirme katsayısı")

    parser.add_argument("--checkpoint-dir", type=str, default="outputs/checkpoints", help="Checkpoint dizini")
    parser.add_argument("--figure-dir", type=str, default="outputs/figures", help="Şekil dizini")
    parser.add_argument("--resume", type=str, default=None, help="Devam etmek için checkpoint yolu")

    args = parser.parse_args()

    create_output_directories()
    os.makedirs(args.checkpoint_dir, exist_ok=True)
    os.makedirs(args.figure_dir, exist_ok=True)

    set_seed(args.seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Kullanılan device: {device}")
    if torch.cuda.is_available():
        print(f"GPU: {torch.cuda.get_device_name(0)}")
        print(f"CUDA sürümü: {torch.version.cuda}")

    print("\nVeri setleri oluşturuluyor...")
    train_loader, val_loader, _ = create_dataloaders(
        batch_size=args.batch_size,
        num_train_samples=args.num_train,
        num_val_samples=args.num_val,
        num_test_samples=0,
        num_points=args.num_points,
        seed=args.seed,
        augment_train=True,
    )

    print(f"Eğitim örnek sayısı: {args.num_train}")
    print(f"Doğrulama örnek sayısı: {args.num_val}")
    print(f"Eğitim batch sayısı: {len(train_loader)}")
    print(f"Doğrulama batch sayısı: {len(val_loader)}")

    print("\nModel oluşturuluyor...")
    model = PointNetMultiTask(
        num_object_classes=10,
        num_defect_classes=2,
        feature_transform=args.feature_transform,
        dropout=args.dropout,
    ).to(device)

    # Model konfigürasyonunu kaydet
    model_config = {
        "num_object_classes": 10,
        "num_defect_classes": 2,
        "feature_transform": args.feature_transform,
        "dropout": args.dropout,
        "num_points": args.num_points
    }

    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Toplam parametre sayısı: {total_params:,}")
    print(f"Eğitilebilir parametre sayısı: {trainable_params:,}")

    optimizer = optim.Adam(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    criterion = nn.CrossEntropyLoss()
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="min", factor=0.5, patience=4)

    start_epoch = 0
    if args.resume:
        print(f"\nCheckpoint yükleniyor: {args.resume}")
        checkpoint = torch.load(args.resume, map_location=device)
        model.load_state_dict(checkpoint["model_state_dict"])
        optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
        start_epoch = checkpoint["epoch"] + 1
        print(f"{start_epoch}. epoch'tan devam ediliyor.")

    history = {
        "epoch": [],
        "train_loss": [],
        "val_loss": [],
        "train_object_loss": [],
        "val_object_loss": [],
        "train_defect_loss": [],
        "val_defect_loss": [],
        "train_object_acc": [],
        "val_object_acc": [],
        "train_defect_acc": [],
        "val_defect_acc": [],
        "learning_rate": [],
    }

    best_val_defect_acc = 0.0
    best_epoch = -1
    epochs_without_improvement = 0

    # Veri yükleyici kontrolü
    if train_loader is None or val_loader is None:
        print("HATA: Eğitim veya doğrulama veri seti oluşturulamadı.")
        print("num_train ve num_val değerleri 0'dan büyük olmalıdır.")
        return
    
    print("\nEğitim başlıyor...")
    print(f"Epoch sayısı: {args.epochs}")
    print(f"Batch boyutu: {args.batch_size}")
    print(f"Öğrenme oranı: {args.lr}")
    print(f"Weight decay: {args.weight_decay}")
    print(f"Kusur loss ağırlığı: {args.defect_weight}")
    print(f"Early stopping patience: {args.patience}")
    print(f"Gradient clipping max norm: {args.grad_clip}")
    print(f"Dropout: {args.dropout}")
    print(f"Feature transform: {args.feature_transform}")

    start_time = time.time()

    for epoch in range(start_epoch, args.epochs):
        print(f"\n{'=' * 60}")
        print(f"Epoch {epoch + 1}/{args.epochs}")
        print(f"{'=' * 60}")

        train_loss, train_obj_loss, train_def_loss, train_obj_acc, train_def_acc = train_epoch(
            model=model,
            train_loader=train_loader,
            optimizer=optimizer,
            criterion=criterion,
            device=device,
            feature_transform=args.feature_transform,
            lambda_reg=args.lambda_reg,
            defect_weight=args.defect_weight,
            grad_clip=args.grad_clip,
        )

        val_loss, val_obj_loss, val_def_loss, val_obj_acc, val_def_acc = validate(
            model=model,
            val_loader=val_loader,
            criterion=criterion,
            device=device,
            defect_weight=args.defect_weight,
        )

        scheduler.step(val_loss)
        current_lr = optimizer.param_groups[0]["lr"]

        history["epoch"].append(epoch + 1)
        history["train_loss"].append(train_loss)
        history["val_loss"].append(val_loss)
        history["train_object_loss"].append(train_obj_loss)
        history["val_object_loss"].append(val_obj_loss)
        history["train_defect_loss"].append(train_def_loss)
        history["val_defect_loss"].append(val_def_loss)
        history["train_object_acc"].append(train_obj_acc)
        history["val_object_acc"].append(val_obj_acc)
        history["train_defect_acc"].append(train_def_acc)
        history["val_defect_acc"].append(val_def_acc)
        history["learning_rate"].append(current_lr)

        avg_val_acc = (val_obj_acc + val_def_acc) / 2.0

        print(f"\nEpoch {epoch + 1} Özeti:")
        print(f"  Eğitim Loss: {train_loss:.4f} | Doğrulama Loss: {val_loss:.4f}")
        print(f"  Eğitim Nesne Loss: {train_obj_loss:.4f} | Doğrulama Nesne Loss: {val_obj_loss:.4f}")
        print(f"  Eğitim Kusur Loss: {train_def_loss:.4f} | Doğrulama Kusur Loss: {val_def_loss:.4f}")
        print(f"  Eğitim Nesne Doğruluğu: {train_obj_acc:.4f} | Doğrulama Nesne Doğruluğu: {val_obj_acc:.4f}")
        print(f"  Eğitim Kusur Doğruluğu: {train_def_acc:.4f} | Doğrulama Kusur Doğruluğu: {val_def_acc:.4f}")
        print(f"  Ortalama Doğrulama Doğruluğu: {avg_val_acc:.4f}")
        print(f"  Güncel öğrenme oranı: {current_lr:.6f}")

        if val_def_acc > best_val_defect_acc:
            best_val_defect_acc = val_def_acc
            best_epoch = epoch + 1
            epochs_without_improvement = 0

            checkpoint_path = os.path.join(args.checkpoint_dir, "best_model.pth")
            save_checkpoint(
                model=model,
                optimizer=optimizer,
                epoch=epoch,
                object_acc=val_obj_acc,
                defect_acc=val_def_acc,
                checkpoint_path=checkpoint_path,
                model_config=model_config,
            )
            print(f"  ★ En iyi model kaydedildi! Kusur doğruluğu: {best_val_defect_acc:.4f}")
        else:
            epochs_without_improvement += 1
            print(f"  Early stopping sayacı: {epochs_without_improvement}/{args.patience}")

        if (epoch + 1) % 5 == 0:
            checkpoint_path = os.path.join(args.checkpoint_dir, f"checkpoint_epoch_{epoch + 1}.pth")
            save_checkpoint(
                model=model,
                optimizer=optimizer,
                epoch=epoch,
                object_acc=val_obj_acc,
                defect_acc=val_def_acc,
                checkpoint_path=checkpoint_path,
                model_config=model_config,
            )

        if epochs_without_improvement >= args.patience:
            print(f"\nEarly stopping aktif oldu. {args.patience} epoch boyunca doğrulama kusur doğruluğu iyileşmedi.")
            break

    elapsed_time = time.time() - start_time

    print("\nEğitim grafikleri çiziliyor...")
    plot_path = os.path.join(args.figure_dir, "training_curves.png")
    plot_training_curves(
        history["train_loss"],
        history["val_loss"],
        history["train_object_acc"],
        history["val_object_acc"],
        history["train_defect_acc"],
        history["val_defect_acc"],
        plot_path,
    )

    csv_path = os.path.join("outputs/logs", "training_history.csv")
    os.makedirs(os.path.dirname(csv_path), exist_ok=True)
    save_training_history_csv(history, csv_path)

    # Son modeli kaydet
    last_model_path = os.path.join(args.checkpoint_dir, "last_model.pth")
    save_checkpoint(
        model=model,
        optimizer=optimizer,
        epoch=args.epochs - 1,
        model_config=model_config,
        object_acc=history["val_object_acc"][-1] if history["val_object_acc"] else 0,
        defect_acc=history["val_defect_acc"][-1] if history["val_defect_acc"] else 0,
        checkpoint_path=last_model_path,
    )

    print(f"\n{'=' * 60}")
    print("EĞİTİM TAMAMLANDI!")
    print(f"{'=' * 60}")
    print(f"Toplam süre: {elapsed_time / 60:.2f} dakika")
    print(f"En iyi epoch: {best_epoch}")
    print(f"En iyi doğrulama nesne doğruluğu: {history['val_object_acc'][best_epoch-1]:.4f}")
    print(f"En iyi doğrulama kusur doğruluğu: {best_val_defect_acc:.4f}")
    print(f"\nKayıtlı dosyalar:")
    print(f"  En iyi model: {os.path.join(args.checkpoint_dir, 'best_model.pth')}")
    print(f"  Son model: {last_model_path}")
    print(f"  Eğitim geçmişi: {csv_path}")
    print(f"  Eğitim grafikleri: {plot_path}")
    print(f"{'=' * 60}")


if __name__ == "__main__":
    main()
