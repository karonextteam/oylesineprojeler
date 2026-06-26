"""
Yardımcı Fonksiyonlar
Bu modül, projede kullanılan yardımcı fonksiyonları içerir.
"""

import numpy as np
import torch
import matplotlib.pyplot as plt
from typing import List, Tuple
import os


def save_checkpoint(model: torch.nn.Module, optimizer: torch.optim.Optimizer,
                   epoch: int, object_acc: float, defect_acc: float,
                   checkpoint_path: str, model_config: dict = None) -> None:
    """
    Model checkpoint'ini kaydeder.
    
    Args:
        model: Eğitilmiş model
        optimizer: Optimizer
        epoch: Epoch sayısı
        object_acc: Nesne sınıflandırma doğruluğu
        defect_acc: Kusur sınıflandırma doğruluğu
        checkpoint_path: Kayıt yolu
        model_config: Model konfigürasyonu (opsiyonel)
    """
    checkpoint = {
        'epoch': epoch,
        'model_state_dict': model.state_dict(),
        'optimizer_state_dict': optimizer.state_dict(),
        'object_acc': object_acc,
        'defect_acc': defect_acc
    }
    
    if model_config is not None:
        checkpoint['model_config'] = model_config
    
    torch.save(checkpoint, checkpoint_path)
    print(f"Checkpoint kaydedildi: {checkpoint_path}")


def load_checkpoint(checkpoint_path: str, model: torch.nn.Module,
                   optimizer: torch.optim.Optimizer = None) -> dict:
    """
    Model checkpoint'ini yükler.
    
    Args:
        checkpoint_path: Checkpoint dosya yolu
        model: Model instance
        optimizer: Optimizer instance (opsiyonel)
        
    Returns:
        Checkpoint bilgileri içeren sözlük
    """
    checkpoint = torch.load(checkpoint_path)
    model.load_state_dict(checkpoint['model_state_dict'], strict=True)
    
    if optimizer is not None:
        optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
    
    print(f"Checkpoint yüklendi: {checkpoint_path}")
    print(f"Epoch: {checkpoint['epoch']}")
    print(f"Nesne Doğruluğu: {checkpoint['object_acc']:.4f}")
    print(f"Kusur Doğruluğu: {checkpoint['defect_acc']:.4f}")
    
    if 'model_config' in checkpoint:
        print(f"Model Konfigürasyonu: {checkpoint['model_config']}")
    
    return checkpoint


def plot_training_curves(train_losses: List[float], val_losses: List[float],
                        train_object_accs: List[float], val_object_accs: List[float],
                        train_defect_accs: List[float], val_defect_accs: List[float],
                        save_path: str) -> None:
    """
    Eğitim eğrilerini çizer ve kaydeder (eski format - uyumluluk için).
    
    Args:
        train_losses: Eğitim loss değerleri
        val_losses: Doğrulama loss değerleri
        train_object_accs: Eğitim nesne doğrulukları
        val_object_accs: Doğrulama nesne doğrulukları
        train_defect_accs: Eğitim kusur doğrulukları
        val_defect_accs: Doğrulama kusur doğrulukları
        save_path: Kayıt yolu
    """
    epochs = range(1, len(train_losses) + 1)
    
    # Ayrı grafikler oluştur
    fig_dir = os.path.dirname(save_path)
    os.makedirs(fig_dir, exist_ok=True)
    
    # 1. Loss Grafiği
    plt.figure(figsize=(10, 6))
    plt.plot(epochs, train_losses, 'b-', linewidth=2, label='Eğitim Loss')
    plt.plot(epochs, val_losses, 'r-', linewidth=2, label='Doğrulama Loss')
    plt.xlabel('Epoch', fontsize=12)
    plt.ylabel('Loss', fontsize=12)
    plt.title('Eğitim ve Doğrulama Loss', fontsize=14, fontweight='bold')
    plt.legend(fontsize=11)
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    loss_path = os.path.join(fig_dir, 'loss_curve.png')
    plt.savefig(loss_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"Loss grafiği kaydedildi: {loss_path}")
    
    # 2. Nesne Doğruluk Grafiği
    plt.figure(figsize=(10, 6))
    plt.plot(epochs, train_object_accs, 'b-', linewidth=2, label='Eğitim Doğruluğu')
    plt.plot(epochs, val_object_accs, 'r-', linewidth=2, label='Doğrulama Doğruluğu')
    plt.xlabel('Epoch', fontsize=12)
    plt.ylabel('Doğruluk', fontsize=12)
    plt.title('Nesne Sınıflandırma Doğruluğu', fontsize=14, fontweight='bold')
    plt.legend(fontsize=11)
    plt.grid(True, alpha=0.3)
    plt.ylim([0, 1])
    plt.tight_layout()
    obj_acc_path = os.path.join(fig_dir, 'object_accuracy_curve.png')
    plt.savefig(obj_acc_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"Nesne doğruluk grafiği kaydedildi: {obj_acc_path}")
    
    # 3. Kusur Doğruluk Grafiği
    plt.figure(figsize=(10, 6))
    plt.plot(epochs, train_defect_accs, 'b-', linewidth=2, label='Eğitim Doğruluğu')
    plt.plot(epochs, val_defect_accs, 'r-', linewidth=2, label='Doğrulama Doğruluğu')
    plt.xlabel('Epoch', fontsize=12)
    plt.ylabel('Doğruluk', fontsize=12)
    plt.title('Kusur Sınıflandırma Doğruluğu', fontsize=14, fontweight='bold')
    plt.legend(fontsize=11)
    plt.grid(True, alpha=0.3)
    plt.ylim([0, 1])
    plt.tight_layout()
    def_acc_path = os.path.join(fig_dir, 'defect_accuracy_curve.png')
    plt.savefig(def_acc_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"Kusur doğruluk grafiği kaydedildi: {def_acc_path}")
    
    # 4. Doğrulama Özeti Grafiği
    plt.figure(figsize=(10, 6))
    plt.plot(epochs, val_object_accs, 'g-', linewidth=2.5, marker='o', markersize=4, label='Nesne Doğruluğu')
    plt.plot(epochs, val_defect_accs, 'm-', linewidth=2.5, marker='s', markersize=4, label='Kusur Doğruluğu')
    plt.xlabel('Epoch', fontsize=12)
    plt.ylabel('Doğruluk', fontsize=12)
    plt.title('Doğrulama Seti - Görev Karşılaştırması', fontsize=14, fontweight='bold')
    plt.legend(fontsize=11)
    plt.grid(True, alpha=0.3)
    plt.ylim([0, 1])
    plt.tight_layout()
    val_summary_path = os.path.join(fig_dir, 'validation_summary.png')
    plt.savefig(val_summary_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"Doğrulama özeti grafiği kaydedildi: {val_summary_path}")


def calculate_accuracy(predictions: torch.Tensor, targets: torch.Tensor) -> float:
    """
    Sınıflandırma doğruluğunu hesaplar.
    
    Args:
        predictions: Model tahminleri (B, num_classes)
        targets: Gerçek etiketler (B,)
        
    Returns:
        Doğruluk oranı (0-1 arası)
    """
    _, predicted = torch.max(predictions, 1)
    correct = (predicted == targets).sum().item()
    total = targets.size(0)
    accuracy = correct / total
    return accuracy


def set_seed(seed: int = 42) -> None:
    """
    Rastgelelik tohumunu ayarlar (tekrarlanabilirlik için).
    
    Args:
        seed: Tohum değeri
    """
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    # Python random seed
    import random
    random.seed(seed)
    
    # CUDA determinizm
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def create_output_directories(base_dir: str = 'outputs') -> None:
    """
    Çıktı dizinlerini oluşturur.
    
    Args:
        base_dir: Temel çıktı dizini
    """
    directories = [
        os.path.join(base_dir, 'figures'),
        os.path.join(base_dir, 'checkpoints'),
        os.path.join(base_dir, 'logs')
    ]
    
    for directory in directories:
        os.makedirs(directory, exist_ok=True)


def get_class_names() -> List[str]:
    """Nesne sınıf isimlerini döndürür."""
    return [
        'BoxPart', 'CylinderPart', 'ConePart', 'GearDisk', 'BracketPart',
        'PipePart', 'RingPart', 'TJointPart', 'LProfilePart', 'WheelLikePart'
    ]


def get_defect_names() -> List[str]:
    """Kusur durum isimlerini döndürür."""
    return ['Normal', 'Defective']


if __name__ == "__main__":
    # Test
    print("Yardımcı fonksiyonlar testi...")
    
    # Accuracy testi
    predictions = torch.tensor([[0.1, 0.9], [0.8, 0.2], [0.3, 0.7]])
    targets = torch.tensor([1, 0, 1])
    acc = calculate_accuracy(predictions, targets)
    print(f"Doğruluk: {acc:.4f}")
    
    # Dizin oluşturma testi
    create_output_directories()
    print("Çıktı dizinleri oluşturuldu.")
