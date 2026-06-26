"""
Ana Kontrol Scripti
Bu modül, projenin demo ve ana kontrol fonksiyonlarını içerir.
"""

import argparse
import sys
import os

# src dizinini path'e ekle
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from synthetic_shapes import SyntheticShapes
from synthetic_dataset import SyntheticPointCloudDataset, create_dataloaders
from pointnet_model import PointNetMultiTask
import torch


def demo_mode():
    """
    Demo modu: Basit bir demo gösterir.
    """
    print("="*60)
    print("3B Nokta Bulutlarında Kusurlı Ürün Tespiti - Demo")
    print("="*60)
    
    print("\n1. Sentetik Veri Üretimi")
    print("-" * 40)
    shape_generator = SyntheticShapes(num_points=1024)
    
    print("5 farklı geometrik şekil için örnek nokta bulutları üretiliyor...")
    class_names = ['BoxPart', 'CylinderPart', 'ConePart', 'GearDisk', 'BracketPart']
    
    for i, name in enumerate(class_names):
        points = shape_generator.generate_shape(i)
        print(f"  {name}: {points.shape} nokta üretildi")
    
    print("\n2. Veri Seti Oluşturma")
    print("-" * 40)
    print("Normal ve kusurlu örnekler içeren veri seti oluşturuluyor...")
    
    dataset = SyntheticPointCloudDataset(num_samples=100, num_points=1024)
    print(f"Toplam örnek sayısı: {len(dataset)}")
    
    # İlk örneği incele
    sample = dataset[0]
    print(f"\nİlk örnek:")
    print(f"  Nokta şekli: {sample['points'].shape}")
    print(f"  Nesne sınıfı: {class_names[sample['object_class'].item()]}")
    print(f"  Kusur durumu: {'Kusurlu' if sample['defect_status'].item() == 1 else 'Normal'}")
    if sample['defect_type']:
        print(f"  Kusur tipi: {sample['defect_type']}")
    
    print("\n3. Model Oluşturma")
    print("-" * 40)
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Kullanılan device: {device}")
    
    model = PointNetMultiTask(
        num_object_classes=10,
        num_defect_classes=2,
        feature_transform=True
    ).to(device)
    
    total_params = sum(p.numel() for p in model.parameters())
    print(f"Model parametre sayısı: {total_params:,}")
    
    # Test forward pass
    dummy_input = torch.randn(2, 1024, 3).to(device)
    output = model(dummy_input)
    
    print(f"\nTest forward pass:")
    print(f"  Nesne logitleri şekli: {output['object_logits'].shape}")
    print(f"  Kusur logitleri şekli: {output['defect_logits'].shape}")
    
    print("\n" + "="*60)
    print("Demo başarıyla tamamlandı!")
    print("="*60)
    print("\nSonraki adımlar:")
    print("  1. Eğitim için: python src/train.py --epochs 30 --batch-size 32")
    print("  2. Değerlendirme için: python src/evaluate.py --checkpoint outputs/checkpoints/best_model.pth")
    print("  3. Görselleştirme için: python src/visualize.py --mode interactive")
    print("="*60)


def quick_train_mode():
    """
    Hızlı eğitim modu: Küçük veri seti ile hızlı test.
    """
    print("="*60)
    print("Hızlı Eğitim Modu - Test")
    print("="*60)
    
    import subprocess
    
    # Küçük veri seti ile hızlı eğitim
    cmd = [
        sys.executable, 'train.py',
        '--epochs', '5',
        '--batch-size', '16',
        '--num-train', '500',
        '--num-val', '100',
        '--lr', '0.001'
    ]
    
    print(f"Komut: {' '.join(cmd)}")
    print("\nEğitim başlıyor...\n")
    
    result = subprocess.run(cmd, cwd=os.path.dirname(os.path.abspath(__file__)))
    
    if result.returncode == 0:
        print("\nHızlı eğitim tamamlandı!")
    else:
        print("\nEğitim sırasında hata oluştu!")


def full_train_mode(args):
    """
    Tam eğitim modu.
    """
    print("="*60)
    print("Tam Eğitim Modu")
    print("="*60)
    
    import subprocess
    
    cmd = [sys.executable, 'train.py']
    
    if args.epochs:
        cmd.extend(['--epochs', str(args.epochs)])
    if args.batch_size:
        cmd.extend(['--batch-size', str(args.batch_size)])
    if args.num_train:
        cmd.extend(['--num-train', str(args.num_train)])
    if args.lr:
        cmd.extend(['--lr', str(args.lr)])
    if args.feature_transform:
        cmd.append('--feature-transform')
    
    print(f"Komut: {' '.join(cmd)}")
    print("\nEğitim başlıyor...\n")
    
    result = subprocess.run(cmd, cwd=os.path.dirname(os.path.abspath(__file__)))
    
    if result.returncode == 0:
        print("\nEğitim tamamlandı!")
    else:
        print("\nEğitim sırasında hata oluştu!")


def evaluate_mode(args):
    """
    Değerlendirme modu.
    """
    print("="*60)
    print("Değerlendirme Modu")
    print("="*60)
    
    import subprocess
    
    checkpoint = args.checkpoint if args.checkpoint else 'outputs/checkpoints/best_model.pth'
    
    if not os.path.exists(checkpoint):
        print(f"Hata: Checkpoint dosyası bulunamadı: {checkpoint}")
        print("Önce eğitim yapın veya geçerli bir checkpoint yolu belirtin.")
        return
    
    cmd = [
        sys.executable, 'evaluate.py',
        '--checkpoint', checkpoint,
        '--batch-size', str(args.batch_size) if args.batch_size else '32',
        '--num-test', str(args.num_test) if args.num_test else '1000'
    ]
    
    print(f"Komut: {' '.join(cmd)}")
    print("\nDeğerlendirme başlıyor...\n")
    
    result = subprocess.run(cmd, cwd=os.path.dirname(os.path.abspath(__file__)))
    
    if result.returncode == 0:
        print("\nDeğerlendirme tamamlandı!")
    else:
        print("\nDeğerlendirme sırasında hata oluştu!")


def visualize_mode(args):
    """
    Görselleştirme modu.
    """
    print("="*60)
    print("Görselleştirme Modu")
    print("="*60)
    
    import subprocess
    
    cmd = [sys.executable, 'visualize.py', '--mode', args.viz_mode]
    
    if args.class_id is not None:
        cmd.extend(['--class-id', str(args.class_id)])
    if args.num_examples:
        cmd.extend(['--num-examples', str(args.num_examples)])
    
    print(f"Komut: {' '.join(cmd)}")
    print("\nGörselleştirme başlıyor...\n")
    
    result = subprocess.run(cmd, cwd=os.path.dirname(os.path.abspath(__file__)))
    
    if result.returncode == 0:
        print("\nGörselleştirme tamamlandı!")
    else:
        print("\nGörselleştirme sırasında hata oluştu!")


def main():
    parser = argparse.ArgumentParser(
        description='3B Nokta Bulutlarında Kusurlu Ürün Tespiti - Ana Kontrol',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Kullanım örnekleri:
  Demo:           python src/main.py --mode demo
  Hızlı eğitim:   python src/main.py --mode quick-train
  Tam eğitim:     python src/main.py --mode train --epochs 50 --batch-size 32
  Değerlendirme:  python src/main.py --mode evaluate --checkpoint outputs/checkpoints/best_model.pth
  Görselleştirme: python src/main.py --mode visualize --viz-mode interactive
  Demo (model):   python src/main.py --mode demo --checkpoint outputs/checkpoints/best_model.pth
        """
    )
    
    parser.add_argument('--mode', type=str, required=True,
                        choices=['demo', 'quick-train', 'train', 'evaluate', 'visualize'],
                        help='Çalıştırma modu')
    
    # Eğitim argümanları
    parser.add_argument('--epochs', type=int, help='Epoch sayısı')
    parser.add_argument('--batch-size', type=int, help='Batch boyutu')
    parser.add_argument('--num-train', type=int, help='Eğitim örnek sayısı')
    parser.add_argument('--lr', type=float, help='Öğrenme oranı')
    parser.add_argument('--feature-transform', action='store_true',
                        help='Özellik dönüşümü kullan')
    
    # Değerlendirme argümanları
    parser.add_argument('--checkpoint', type=str, help='Checkpoint dosya yolu')
    parser.add_argument('--num-test', type=int, help='Test örnek sayısı')
    
    # Görselleştirme argümanları
    parser.add_argument('--viz-mode', type=str, default='interactive',
                        choices=['examples', 'class', 'interactive', 'demo'],
                        help='Görselleştirme alt modu')
    parser.add_argument('--class-id', type=int, help='Sınıf ID (0-9)')
    parser.add_argument('--num-examples', type=int, help='Örnek sayısı')
    parser.add_argument('--save-figures', action='store_true',
                        help='Rapora uygun demo görselleri kaydet')
    
    args = parser.parse_args()
    
    if args.mode == 'demo':
        if args.save_figures:
            # Demo görselleri kaydet
            from visualize import save_demo_figures
            save_demo_figures(checkpoint_path=args.checkpoint, output_dir='outputs/figures')
        else:
            demo_mode()
    elif args.mode == 'quick-train':
        quick_train_mode()
    elif args.mode == 'train':
        full_train_mode(args)
    elif args.mode == 'evaluate':
        evaluate_mode(args)
    elif args.mode == 'visualize':
        visualize_mode(args)


if __name__ == "__main__":
    main()
