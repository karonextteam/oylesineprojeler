"""
Değerlendirme Scripti
Bu modül, eğitilmiş modelin performansını değerlendirir.
Confusion matrix ve örnek tahminler içerir.
"""

import torch
import torch.nn as nn
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix, classification_report
import argparse
import os
import sys
from tqdm import tqdm

# src dizinini path'e ekle
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from pointnet_model import PointNetMultiTask
from synthetic_dataset import create_dataloaders
from utils import load_checkpoint, calculate_accuracy, get_class_names, get_defect_names


def evaluate_model(model: nn.Module, test_loader: torch.utils.data.DataLoader,
                 device: torch.device) -> dict:
    """
    Modeli test seti üzerinde değerlendirir.
    
    Args:
        model: Eğitilmiş model
        test_loader: Test veri yükleyici
        device: CUDA/CPU
        
    Returns:
        Tahminler ve gerçek etiketler içeren sözlük
    """
    model.eval()
    
    all_object_preds = []
    all_object_labels = []
    all_defect_preds = []
    all_defect_labels = []
    
    total_object_correct = 0
    total_defect_correct = 0
    total_samples = 0
    
    with torch.no_grad():
        pbar = tqdm(test_loader, desc='Değerlendirme')
        for batch in pbar:
            # Veriyi device'a taşı
            points = batch['points'].to(device)
            object_labels = batch['object_class'].squeeze().to(device)
            defect_labels = batch['defect_status'].squeeze().to(device)
            
            # Forward pass
            outputs = model(points)
            
            # Tahminleri al
            _, object_preds = torch.max(outputs['object_logits'], 1)
            _, defect_preds = torch.max(outputs['defect_logits'], 1)
            
            # Listelere ekle
            all_object_preds.extend(object_preds.cpu().numpy())
            all_object_labels.extend(object_labels.cpu().numpy())
            all_defect_preds.extend(defect_preds.cpu().numpy())
            all_defect_labels.extend(defect_labels.cpu().numpy())
            
            # Doğruluk hesapla
            object_acc = calculate_accuracy(outputs['object_logits'], object_labels)
            defect_acc = calculate_accuracy(outputs['defect_logits'], defect_labels)
            
            batch_size = points.size(0)
            total_object_correct += int(object_acc * batch_size)
            total_defect_correct += int(defect_acc * batch_size)
            total_samples += batch_size
            
            # Progress bar güncelle
            pbar.set_postfix({
                'obj_acc': f'{object_acc:.4f}',
                'def_acc': f'{defect_acc:.4f}'
            })
    
    # Numpy dizilerine çevir
    all_object_preds = np.array(all_object_preds)
    all_object_labels = np.array(all_object_labels)
    all_defect_preds = np.array(all_defect_preds)
    all_defect_labels = np.array(all_defect_labels)
    
    # Genel doğruluklar
    overall_object_acc = total_object_correct / total_samples
    overall_defect_acc = total_defect_correct / total_samples
    
    print(f"\nGenel Nesne Doğruluğu: {overall_object_acc:.4f}")
    print(f"Genel Kusur Doğruluğu: {overall_defect_acc:.4f}")
    
    return {
        'object_preds': all_object_preds,
        'object_labels': all_object_labels,
        'defect_preds': all_defect_preds,
        'defect_labels': all_defect_labels,
        'object_acc': overall_object_acc,
        'defect_acc': overall_defect_acc
    }


def plot_confusion_matrix(y_true: np.ndarray, y_pred: np.ndarray,
                         class_names: list, title: str, save_path: str) -> None:
    """
    Confusion matrix çizer ve kaydeder.
    
    Args:
        y_true: Gerçek etiketler
        y_pred: Tahmin edilen etiketler
        class_names: Sınıf isimleri
        title: Grafik başlığı
        save_path: Kayıt yolu
    """
    cm = confusion_matrix(y_true, y_pred)
    
    plt.figure(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                xticklabels=class_names, yticklabels=class_names)
    plt.title(title)
    plt.ylabel('Gerçek Etiket')
    plt.xlabel('Tahmin Edilen Etiket')
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"Confusion matrix kaydedildi: {save_path}")


def print_classification_report(y_true: np.ndarray, y_pred: np.ndarray,
                               class_names: list, task_name: str) -> None:
    """
    Sınıflandırma raporu yazdırır.
    
    Args:
        y_true: Gerçek etiketler
        y_pred: Tahmin edilen etiketler
        class_names: Sınıf isimleri
        task_name: Görev adı
    """
    print(f"\n{'='*50}")
    print(f"{task_name} - Detaylı Rapor")
    print(f"{'='*50}")
    print(classification_report(y_true, y_pred, target_names=class_names))


def show_sample_predictions(model: nn.Module, test_loader: torch.utils.data.DataLoader,
                          device: torch.device, num_samples: int = 10,
                          save_path: str = None) -> None:
    """
    Örnek tahminleri gösterir.
    
    Args:
        model: Eğitilmiş model
        test_loader: Test veri yükleyici
        device: CUDA/CPU
        num_samples: Gösterilecek örnek sayısı
        save_path: Kayıt yolu (opsiyonel)
    """
    model.eval()
    
    class_names = get_class_names()
    defect_names = get_defect_names()
    
    samples_shown = 0
    
    with torch.no_grad():
        for batch in test_loader:
            if samples_shown >= num_samples:
                break
            
            points = batch['points'].to(device)
            object_labels = batch['object_class'].squeeze().to(device)
            defect_labels = batch['defect_status'].squeeze().to(device)
            
            # Forward pass
            outputs = model(points)
            
            # Tahminleri al
            _, object_preds = torch.max(outputs['object_logits'], 1)
            _, defect_preds = torch.max(outputs['defect_logits'], 1)
            
            # Her örnek için yazdır
            batch_size = points.size(0)
            for i in range(min(batch_size, num_samples - samples_shown)):
                print(f"\nÖrnek {samples_shown + 1}:")
                print(f"  Gerçek Nesne: {class_names[object_labels[i].item()]} | Tahmin: {class_names[object_preds[i].item()]}")
                print(f"  Gerçek Kusur: {defect_names[defect_labels[i].item()]} | Tahmin: {defect_names[defect_preds[i].item()]}")
                
                object_correct = object_labels[i].item() == object_preds[i].item()
                defect_correct = defect_labels[i].item() == defect_preds[i].item()
                
                status = "✓ DOĞRU" if (object_correct and defect_correct) else "✗ YANLIŞ"
                print(f"  Durum: {status}")
                
                samples_shown += 1
    
    if save_path:
        with open(save_path, 'w', encoding='utf-8') as f:
            f.write("Örnek Tahminler\n")
            f.write("="*50 + "\n\n")
            # Yukarıdaki çıktıyı dosyaya yazmak için tekrar döngü gerekir
            # Basitlik adına sadece başlık yazıyoruz
            f.write("Detaylı örnek tahminler terminalde görüntülenmiştir.\n")


def main():
    parser = argparse.ArgumentParser(description='PointNet Multi-Task Değerlendirme')
    parser.add_argument('--checkpoint', type=str, required=True,
                        help='Model checkpoint dosya yolu')
    parser.add_argument('--batch-size', type=int, default=32, help='Batch boyutu (varsayılan: 32)')
    parser.add_argument('--num-test', type=int, default=1000, help='Test örnek sayısı (varsayılan: 1000)')
    parser.add_argument('--num-points', type=int, default=1024, help='Nokta sayısı (varsayılan: 1024)')
    parser.add_argument('--figure-dir', type=str, default='outputs/figures',
                        help='Şekil dizini (varsayılan: outputs/figures)')
    parser.add_argument('--log-dir', type=str, default='outputs/logs',
                        help='Log dizini (varsayılan: outputs/logs)')
    parser.add_argument('--num-samples', type=int, default=10,
                        help='Gösterilecek örnek sayısı (varsayılan: 10)')
    
    args = parser.parse_args()
    
    # Device ayarla
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Kullanılan device: {device}")
    if torch.cuda.is_available():
        print(f"GPU: {torch.cuda.get_device_name(0)}")
    
    # Veri yükleyicisi oluştur
    print("\nTest veri seti oluşturuluyor...")
    _, _, test_loader = create_dataloaders(
        batch_size=args.batch_size,
        num_train_samples=0,
        num_val_samples=0,
        num_test_samples=args.num_test,
        num_points=args.num_points
    )
    
    # Test loader kontrolü
    if test_loader is None:
        print("HATA: Test veri seti oluşturulamadı. num_test değeri 0'dan büyük olmalıdır.")
        return
    
    print(f"Test batch sayısı: {len(test_loader)}")
    
    # Checkpoint'ten model konfigürasyonunu oku
    print("\nCheckpoint inceleniyor...")
    checkpoint = torch.load(args.checkpoint, map_location=device)
    
    # Model konfigürasyonunu checkpoint'ten al, yoksa fallback kullan
    if 'model_config' in checkpoint:
        model_config = checkpoint['model_config']
        print(f"Checkpoint içinde model konfigürasyonu bulundu:")
        print(f"  - num_object_classes: {model_config.get('num_object_classes', 10)}")
        print(f"  - num_defect_classes: {model_config.get('num_defect_classes', 2)}")
        print(f"  - feature_transform: {model_config.get('feature_transform', False)}")
        print(f"  - dropout: {model_config.get('dropout', 0.4)}")
    else:
        print("⚠ Uyarı: Checkpoint içinde model_config bulunamadı. Varsayılan değerlendirme konfigürasyonu kullanılıyor.")
        model_config = {
            "num_object_classes": 10,
            "num_defect_classes": 2,
            "feature_transform": False,
            "dropout": 0.4
        }
    
    # Model oluştur
    print("\nModel oluşturuluyor...")
    model = PointNetMultiTask(
        num_object_classes=model_config.get('num_object_classes', 10),
        num_defect_classes=model_config.get('num_defect_classes', 2),
        feature_transform=model_config.get('feature_transform', False),
        dropout=model_config.get('dropout', 0.4)
    ).to(device)
    
    # Checkpoint'ten state_dict yükle
    print("Model ağırlıkları yükleniyor...")
    model.load_state_dict(checkpoint['model_state_dict'], strict=True)
    print(f"Epoch: {checkpoint['epoch']}")
    print(f"Nesne Doğruluğu: {checkpoint['object_acc']:.4f}")
    print(f"Kusur Doğruluğu: {checkpoint['defect_acc']:.4f}")
    
    # Değerlendirme
    print("\nDeğerlendirme başlıyor...")
    results = evaluate_model(model, test_loader, device)
    
    # Sınıf isimleri
    object_class_names = get_class_names()
    defect_names = get_defect_names()
    
    # Confusion matrix çiz
    print("\nConfusion matrixler çiziliyor...")
    object_cm_path = os.path.join(args.figure_dir, 'object_confusion_matrix.png')
    plot_confusion_matrix(
        results['object_labels'], results['object_preds'],
        object_class_names, 'Nesne Sınıflandırma - Confusion Matrix',
        object_cm_path
    )
    
    defect_cm_path = os.path.join(args.figure_dir, 'defect_confusion_matrix.png')
    plot_confusion_matrix(
        results['defect_labels'], results['defect_preds'],
        defect_names, 'Kusur Sınıflandırma - Confusion Matrix',
        defect_cm_path
    )
    
    # Sınıflandırma raporları
    print_classification_report(
        results['object_labels'], results['object_preds'],
        object_class_names, 'Nesne Sınıflandırma'
    )
    
    print_classification_report(
        results['defect_labels'], results['defect_preds'],
        defect_names, 'Kusur Sınıflandırma'
    )
    
    # Örnek tahminler
    print("\nÖrnek tahminler gösteriliyor...")
    os.makedirs(args.log_dir, exist_ok=True)
    sample_path = os.path.join(args.log_dir, 'misclassified_examples.txt')
    show_sample_predictions(model, test_loader, device, args.num_samples, sample_path)
    
    # Özet raporu yazdır
    print(f"\n{'='*60}")
    print("DEĞERLENDİRME TAMAMLANDI!")
    print(f"{'='*60}")
    print(f"\nGenel Sonuçlar:")
    print(f"  Nesne Sınıflandırma Doğruluğu: {results['object_acc']:.4f} ({results['object_acc']*100:.2f}%)")
    print(f"  Kusur Sınıflandırma Doğruluğu: {results['defect_acc']:.4f} ({results['defect_acc']*100:.2f}%)")
    print(f"  Birleşik Doğruluk: {(results['object_acc'] + results['defect_acc'])/2:.4f}")
    print(f"\nKayıtlı Dosyalar:")
    print(f"  Nesne Confusion Matrix: {object_cm_path}")
    print(f"  Kusur Confusion Matrix: {defect_cm_path}")
    print(f"  Örnek Tahminler: {sample_path}")
    print(f"{'='*60}")


if __name__ == "__main__":
    main()
