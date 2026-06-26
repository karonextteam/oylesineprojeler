"""
3D Görselleştirme Scripti
Bu modül, Open3D kullanarak nokta bulutlarını görselleştirir.
Normal ve kusurlu örnekleri farklı renklerle gösterir.
"""

import numpy as np
import open3d as o3d
import argparse
import os
import sys
import torch
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D

# src dizinini path'e ekle
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from synthetic_shapes import SyntheticShapes
from synthetic_dataset import SyntheticPointCloudDataset
from utils import get_class_names, get_defect_names
from pointnet_model import PointNetMultiTask


def visualize_point_cloud(points: np.ndarray, color: list = None,
                          title: str = "Point Cloud") -> None:
    """
    Nokta bulutunu görselleştirir.
    
    Args:
        points: (N, 3) nokta koordinatları
        color: Renk [R, G, B] (0-1 arası)
        title: Pencere başlığı
    """
    pcd = o3d.geometry.PointCloud()
    pcd.points = o3d.utility.Vector3dVector(points)
    
    if color is not None:
        pcd.paint_uniform_color(color)
    else:
        # Rastgele gri tonlama
        colors = np.random.uniform(0.5, 0.8, (len(points), 3))
        pcd.colors = o3d.utility.Vector3dVector(colors)
    
    # Bounding box çiz
    bbox = pcd.get_axis_aligned_bounding_box()
    bbox.color = (1, 1, 0)  # Sarı bounding box
    
    # Görselleştir
    o3d.visualization.draw_geometries([pcd, bbox], window_name=title, width=800, height=600)


def visualize_multiple_point_clouds(point_clouds: list, colors: list,
                                    titles: list = None) -> None:
    """
    Birden fazla nokta bulutunu yan yana görselleştirir.
    
    Args:
        point_clouds: Nokta bulutu listesi
        colors: Renk listesi
        titles: Başlık listesi (opsiyonel)
    """
    geometries = []
    
    for i, (points, color) in enumerate(zip(point_clouds, colors)):
        pcd = o3d.geometry.PointCloud()
        pcd.points = o3d.utility.Vector3dVector(points)
        pcd.paint_uniform_color(color)
        
        # Bounding box
        bbox = pcd.get_axis_aligned_bounding_box()
        bbox.color = (1, 1, 0)
        
        geometries.append(pcd)
        geometries.append(bbox)
    
    title = " ".join(titles) if titles else "Multiple Point Clouds"
    o3d.visualization.draw_geometries(geometries, window_name=title, width=1200, height=800)


def generate_and_visualize_examples(num_examples: int = 5) -> None:
    """
    Normal ve kusurlu örnekler üretir ve görselleştirir.
    
    Args:
        num_examples: Her sınıf için örnek sayısı
    """
    print("Örnek nokta bulutları üretiliyor...")
    
    shape_generator = SyntheticShapes(num_points=1024)
    dataset = SyntheticPointCloudDataset(num_samples=num_examples * 2, num_points=1024)
    
    class_names = get_class_names()
    defect_names = get_defect_names()
    
    # Normal örnekler (yeşil)
    normal_clouds = []
    normal_titles = []
    
    # Kusurlu örnekler (kırmızı)
    defective_clouds = []
    defective_titles = []
    
    for i in range(min(num_examples, len(dataset))):
        sample = dataset[i]
        points = sample['points'].numpy()
        object_class = sample['object_class'].item()
        defect_status = sample['defect_status'].item()
        defect_type = sample['defect_type']
        
        if defect_status == 0:  # Normal
            normal_clouds.append(points)
            normal_titles.append(f"{class_names[object_class]} - Normal")
        else:  # Kusurlu
            defective_clouds.append(points)
            defective_titles.append(f"{class_names[object_class]} - {defect_names[1]} ({defect_type})")
    
    print(f"\nNormal örnek sayısı: {len(normal_clouds)}")
    print(f"Kusurlu örnek sayısı: {len(defective_clouds)}")
    
    # Normal örnekleri göster
    if normal_clouds:
        print("\nNormal örnekler görselleştiriliyor (Yeşil)...")
        for i, (cloud, title) in enumerate(zip(normal_clouds, normal_titles)):
            print(f"  {i+1}. {title}")
            visualize_point_cloud(cloud, color=[0, 1, 0], title=title)
    
    # Kusurlu örnekleri göster
    if defective_clouds:
        print("\nKusurlu örnekler görselleştiriliyor (Kırmızı)...")
        for i, (cloud, title) in enumerate(zip(defective_clouds, defective_titles)):
            print(f"  {i+1}. {title}")
            visualize_point_cloud(cloud, color=[1, 0, 0], title=title)


def visualize_by_class(class_id: int, num_normal: int = 3, num_defective: int = 3) -> None:
    """
    Belirli bir sınıf için normal ve kusurlu örnekleri görselleştirir.
    
    Args:
        class_id: Sınıf ID (0-4)
        num_normal: Normal örnek sayısı
        num_defective: Kusurlu örnek sayısı
    """
    class_names = get_class_names()
    defect_names = get_defect_names()
    
    print(f"\n{class_names[class_id]} sınıfı için örnekler üretiliyor...")
    
    shape_generator = SyntheticShapes(num_points=1024)
    
    # Normal örnekler
    normal_clouds = []
    for _ in range(num_normal):
        points = shape_generator.generate_shape(class_id)
        # Normalize et
        centroid = np.mean(points, axis=0)
        points = points - centroid
        max_dist = np.max(np.linalg.norm(points, axis=1))
        if max_dist > 0:
            points = points / max_dist
        normal_clouds.append(points)
    
    # Kusurlu örnekler (basit gürültü ile)
    defective_clouds = []
    for _ in range(num_defective):
        points = shape_generator.generate_shape(class_id)
        # Normalize et
        centroid = np.mean(points, axis=0)
        points = points - centroid
        max_dist = np.max(np.linalg.norm(points, axis=1))
        if max_dist > 0:
            points = points / max_dist
        # Gürültü ekle
        noise = np.random.normal(0, 0.05, points.shape)
        points = points + noise
        defective_clouds.append(points)
    
    # Yan yana göster
    all_clouds = normal_clouds + defective_clouds
    all_colors = [[0, 1, 0]] * num_normal + [[1, 0, 0]] * num_defective
    all_titles = [f"{class_names[class_id]} - Normal"] * num_normal + [f"{class_names[class_id]} - Kusurlu"] * num_defective
    
    print(f"Normal: {num_normal}, Kusurlu: {num_defective}")
    visualize_multiple_point_clouds(all_clouds, all_colors, all_titles)


def interactive_visualization() -> None:
    """
    İnteraktif görselleştirme modu.
    Kullanıcı sınıf seçer ve örnekleri görür.
    """
    class_names = get_class_names()
    
    print("\n" + "="*50)
    print("İnteraktif 3D Görselleştirme")
    print("="*50)
    print("\nSınıf seçin:")
    for i, name in enumerate(class_names):
        print(f"  {i}: {name}")
    print(f"  5: Tüm sınıflar (rastgele örnekler)")
    print(f"  q: Çıkış")
    
    while True:
        try:
            choice = input("\nSeçiminiz: ").strip()
            
            if choice.lower() == 'q':
                print("Çıkılıyor...")
                break
            
            class_id = int(choice)
            
            if class_id == 5:
                generate_and_visualize_examples(num_examples=2)
            elif 0 <= class_id <= 4:
                visualize_by_class(class_id, num_normal=2, num_defective=2)
            else:
                print("Geçersiz seçim! 0-5 arası bir sayı girin.")
        
        except ValueError:
            print("Geçersiz giriş! Sayı girin veya 'q' ile çıkın.")
        except KeyboardInterrupt:
            print("\nÇıkılıyor...")
            break


def save_demo_figures(checkpoint_path: str = None, output_dir: str = "outputs/figures") -> None:
    """
    Rapora uygun demo görselleri üretir ve kaydeder.
    Matplotlib 3D scatter kullanarak PNG dosyaları oluşturur.
    
    Args:
        checkpoint_path: Model checkpoint yolu
        output_dir: Çıktı dizini
    """
    os.makedirs(output_dir, exist_ok=True)
    
    # Eski demo görselleri sil
    demo_files = [
        os.path.join(output_dir, 'demo_normal_example.png'),
        os.path.join(output_dir, 'demo_defective_example.png'),
        os.path.join(output_dir, 'prediction_examples.png')
    ]
    
    for file_path in demo_files:
        if os.path.exists(file_path):
            os.remove(file_path)
            print(f"Eski görsel silindi: {file_path}")
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    # Checkpoint yükle
    if checkpoint_path is None or not os.path.exists(checkpoint_path):
        print("Uyarı: Checkpoint dosyası bulunamadı. Demo görselleri üretilmeyecek.")
        return
    
    print("Checkpoint yükleniyor...")
    checkpoint = torch.load(checkpoint_path, map_location=device)
    
    if 'model_config' in checkpoint:
        model_config = checkpoint['model_config']
    else:
        print("⚠ Uyarı: Checkpoint içinde model_config bulunamadı. Varsayılan değerler kullanılıyor.")
        model_config = {
            "num_object_classes": 10,
            "num_defect_classes": 2,
            "feature_transform": False,
            "dropout": 0.4
        }
    
    # Model oluştur
    model = PointNetMultiTask(
        num_object_classes=model_config.get('num_object_classes', 10),
        num_defect_classes=model_config.get('num_defect_classes', 2),
        feature_transform=model_config.get('feature_transform', False),
        dropout=model_config.get('dropout', 0.4)
    ).to(device)
    
    model.load_state_dict(checkpoint['model_state_dict'], strict=True)
    model.eval()
    
    class_names = get_class_names()
    defect_names = get_defect_names()
    defect_types = [
        "missing_part", "deformation", "local_noise", "scale_distortion",
        "surface_bump", "surface_dent", "hole_defect", "edge_damage",
        "warped_axis", "partial_collapse"
    ]
    
    # Veri seti oluştur
    print("Veri seti oluşturuluyor...")
    dataset = SyntheticPointCloudDataset(num_samples=200, num_points=1024, split='test')
    
    # İyi temsil eden normal ve kusurlu örnekler bul
    # Normal örnek: BoxPart, CylinderPart, ConePart veya GearDisk
    # Kusurlu örnek: missing_part, edge_damage, surface_dent veya deformation
    
    good_normal_classes = [0, 1, 2, 3]  # BoxPart, CylinderPart, ConePart, GearDisk
    good_defect_types = ['missing_part', 'edge_damage', 'surface_dent', 'deformation']
    
    normal_samples = []
    defective_samples = []
    
    for i in range(len(dataset)):
        sample = dataset[i]
        obj_class = sample['object_class'].item()
        def_status = sample['defect_status'].item()
        def_type = sample['defect_type']
        
        # Normal örnek seçimi
        if def_status == 0 and obj_class in good_normal_classes and len(normal_samples) == 0:
            normal_samples.append((i, sample))
        
        # Kusurlu örnek seçimi
        if def_status == 1 and obj_class in good_normal_classes and def_type in good_defect_types and len(defective_samples) == 0:
            defective_samples.append((i, sample))
        
        if len(normal_samples) > 0 and len(defective_samples) > 0:
            break
    
    if not normal_samples or not defective_samples:
        print("Uyarı: İdeal örnekler bulunamadı. Herhangi bir normal ve kusurlu örnek kullanılıyor...")
        normal_samples = []
        defective_samples = []
        
        for i in range(len(dataset)):
            sample = dataset[i]
            if sample['defect_status'].item() == 0 and len(normal_samples) == 0:
                normal_samples.append((i, sample))
            elif sample['defect_status'].item() == 1 and len(defective_samples) == 0:
                defective_samples.append((i, sample))
            
            if len(normal_samples) > 0 and len(defective_samples) > 0:
                break
    
    if not normal_samples or not defective_samples:
        print("Hata: Normal veya kusurlu örnek bulunamadı!")
        return
    
    # Normal örnek görseli
    print("Normal örnek görseli üretiliyor...")
    idx, sample = normal_samples[0]
    points = sample['points'].numpy()
    
    fig = plt.figure(figsize=(11, 9))
    ax = fig.add_subplot(111, projection='3d')
    fig.patch.set_facecolor('white')
    ax.set_facecolor('white')
    
    # Noktaları çiz (yeşil) - daha büyük
    ax.scatter(points[:, 0], points[:, 1], points[:, 2], c='green', s=30, alpha=0.7)
    
    # Bounding box çiz (yeşil) - ince çizgi
    min_coords = points.min(axis=0)
    max_coords = points.max(axis=0)
    
    # Bounding box köşeleri
    corners = np.array([
        [min_coords[0], min_coords[1], min_coords[2]],
        [max_coords[0], min_coords[1], min_coords[2]],
        [max_coords[0], max_coords[1], min_coords[2]],
        [min_coords[0], max_coords[1], min_coords[2]],
        [min_coords[0], min_coords[1], max_coords[2]],
        [max_coords[0], min_coords[1], max_coords[2]],
        [max_coords[0], max_coords[1], max_coords[2]],
        [min_coords[0], max_coords[1], max_coords[2]]
    ])
    
    # Bounding box kenarları
    edges = [
        [0, 1], [1, 2], [2, 3], [3, 0],  # alt yüz
        [4, 5], [5, 6], [6, 7], [7, 4],  # üst yüz
        [0, 4], [1, 5], [2, 6], [3, 7]   # dikey kenarlar
    ]
    
    for edge in edges:
        points_edge = corners[edge]
        ax.plot3D(*points_edge.T, 'g-', linewidth=1.5)
    
    # Model tahmini
    with torch.no_grad():
        points_tensor = torch.from_numpy(points).unsqueeze(0).to(device)
        output = model(points_tensor)
        obj_pred = output['object_logits'].argmax(dim=1).item()
        def_pred = output['defect_logits'].argmax(dim=1).item()
        def_prob = torch.softmax(output['defect_logits'], dim=1)[0, 1].item()
    
    obj_true = sample['object_class'].item()
    def_true = sample['defect_status'].item()
    
    title = f"Normal Örnek - Gerçek: {class_names[obj_true]} | Tahmin: {class_names[obj_pred]}\n"
    title += f"Durum: {defect_names[def_true]} | Tahmin: {defect_names[def_pred]} | Kusur Olasılığı: {def_prob:.2%}"
    
    ax.set_xlabel('X', fontsize=9)
    ax.set_ylabel('Y', fontsize=9)
    ax.set_zlabel('Z', fontsize=9)
    ax.tick_params(labelsize=8)
    ax.set_title(title, fontsize=11, fontweight='bold', pad=15)
    ax.grid(True, alpha=0.2)
    
    normal_path = os.path.join(output_dir, 'demo_normal_example.png')
    plt.tight_layout()
    plt.savefig(normal_path, dpi=300, bbox_inches='tight', facecolor='white')
    plt.close()
    print(f"✓ Normal örnek kaydedildi: {normal_path}")
    
    # Kusurlu örnek görseli
    print("Kusurlu örnek görseli üretiliyor...")
    idx, sample = defective_samples[0]
    points = sample['points'].numpy()
    
    fig = plt.figure(figsize=(11, 9))
    ax = fig.add_subplot(111, projection='3d')
    fig.patch.set_facecolor('white')
    ax.set_facecolor('white')
    
    # Noktaları çiz (kırmızı) - daha büyük
    ax.scatter(points[:, 0], points[:, 1], points[:, 2], c='red', s=30, alpha=0.7)
    
    # Bounding box çiz (kırmızı) - ince çizgi
    min_coords = points.min(axis=0)
    max_coords = points.max(axis=0)
    
    corners = np.array([
        [min_coords[0], min_coords[1], min_coords[2]],
        [max_coords[0], min_coords[1], min_coords[2]],
        [max_coords[0], max_coords[1], min_coords[2]],
        [min_coords[0], max_coords[1], min_coords[2]],
        [min_coords[0], min_coords[1], max_coords[2]],
        [max_coords[0], min_coords[1], max_coords[2]],
        [max_coords[0], max_coords[1], max_coords[2]],
        [min_coords[0], max_coords[1], max_coords[2]]
    ])
    
    for edge in edges:
        points_edge = corners[edge]
        ax.plot3D(*points_edge.T, 'r-', linewidth=1.5)
    
    # Model tahmini
    with torch.no_grad():
        points_tensor = torch.from_numpy(points).unsqueeze(0).to(device)
        output = model(points_tensor)
        obj_pred = output['object_logits'].argmax(dim=1).item()
        def_pred = output['defect_logits'].argmax(dim=1).item()
        def_prob = torch.softmax(output['defect_logits'], dim=1)[0, 1].item()
    
    obj_true = sample['object_class'].item()
    def_true = sample['defect_status'].item()
    def_type = sample['defect_type'] if sample['defect_type'] else "N/A"
    
    title = f"Kusurlu Örnek - Gerçek: {class_names[obj_true]} | Tahmin: {class_names[obj_pred]}\n"
    title += f"Kusur: {def_type} | Tahmin: {defect_names[def_pred]} | Kusur Olasılığı: {def_prob:.2%}"
    
    ax.set_xlabel('X', fontsize=9)
    ax.set_ylabel('Y', fontsize=9)
    ax.set_zlabel('Z', fontsize=9)
    ax.tick_params(labelsize=8)
    ax.set_title(title, fontsize=11, fontweight='bold', pad=15)
    ax.grid(True, alpha=0.2)
    
    defective_path = os.path.join(output_dir, 'demo_defective_example.png')
    plt.tight_layout()
    plt.savefig(defective_path, dpi=300, bbox_inches='tight', facecolor='white')
    plt.close()
    print(f"✓ Kusurlu örnek kaydedildi: {defective_path}")
    
    # Tahmin örnekleri (2x2 grid: 2 normal + 2 kusurlu)
    print("Tahmin örnekleri görseli üretiliyor...")
    fig, axes = plt.subplots(2, 2, figsize=(13, 11))
    fig.suptitle('Model Tahminleri - Normal ve Kusurlu Örnekler', fontsize=13, fontweight='bold', y=0.98)
    fig.patch.set_facecolor('white')
    
    normal_count = 0
    defective_count = 0
    
    for i in range(len(dataset)):
        if normal_count >= 2 and defective_count >= 2:
            break
        
        sample = dataset[i]
        def_true = sample['defect_status'].item()
        
        # Normal örnek için
        if def_true == 0 and normal_count < 2:
            row = 0
            col = normal_count
            normal_count += 1
        # Kusurlu örnek için
        elif def_true == 1 and defective_count < 2:
            row = 1
            col = defective_count
            defective_count += 1
        else:
            continue
        
        points = sample['points'].numpy()
        
        with torch.no_grad():
            points_tensor = torch.from_numpy(points).unsqueeze(0).to(device)
            output = model(points_tensor)
            obj_pred = output['object_logits'].argmax(dim=1).item()
            def_pred = output['defect_logits'].argmax(dim=1).item()
            def_prob = torch.softmax(output['defect_logits'], dim=1)[0, 1].item()
        
        obj_true = sample['object_class'].item()
        def_type = sample['defect_type'] if sample['defect_type'] else "N/A"
        
        ax = axes[row, col]
        ax.set_facecolor('white')
        
        # Renk seçimi
        color = 'red' if def_true == 1 else 'green'
        
        ax.scatter(points[:, 0], points[:, 1], points[:, 2], c=color, s=20, alpha=0.7)
        
        # Başlık
        status_text = "Kusurlu" if def_true == 1 else "Normal"
        pred_status = "Kusurlu" if def_pred == 1 else "Normal"
        
        title = f"Gerçek: {class_names[obj_true]} | Tahmin: {class_names[obj_pred]}\n"
        title += f"{status_text} → {pred_status} | Kusur Olasılığı: {def_prob:.1%}"
        if def_type != "N/A":
            title += f"\n({def_type})"
        
        ax.set_title(title, fontsize=9, fontweight='bold', pad=8)
        ax.set_xlabel('X', fontsize=8)
        ax.set_ylabel('Y', fontsize=8)
        ax.set_zlabel('Z', fontsize=8)
        ax.tick_params(labelsize=7)
        ax.grid(True, alpha=0.2)
    
    prediction_path = os.path.join(output_dir, 'prediction_examples.png')
    plt.tight_layout()
    plt.savefig(prediction_path, dpi=300, bbox_inches='tight', facecolor='white')
    plt.close()
    print(f"✓ Tahmin örnekleri kaydedildi: {prediction_path}")
    
    print("\n✓ Tüm demo görselleri başarıyla üretildi!")


def demo_with_predictions(checkpoint_path: str = None, num_examples: int = 5) -> None:
    """
    Eğitilmiş model ile tahminler yaparak örnekleri görselleştirir.
    
    Args:
        checkpoint_path: Model checkpoint yolu
        num_examples: Gösterilecek örnek sayısı
    """
    import torch
    import sys
    from pointnet_model import PointNetMultiTask
    from synthetic_dataset import SyntheticPointCloudDataset
    from utils import get_class_names, get_defect_names
    
    if checkpoint_path is None or not os.path.exists(checkpoint_path):
        print("Uyarı: Checkpoint dosyası bulunamadı. Model tahminleri gösterilmeyecek.")
        generate_and_visualize_examples(num_examples=num_examples)
        return
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    # Checkpoint yükle ve model konfigürasyonunu oku
    checkpoint = torch.load(checkpoint_path, map_location=device)
    
    if 'model_config' in checkpoint:
        model_config = checkpoint['model_config']
    else:
        print("⚠ Uyarı: Checkpoint içinde model_config bulunamadı. Varsayılan değerler kullanılıyor.")
        model_config = {
            "num_object_classes": 10,
            "num_defect_classes": 2,
            "feature_transform": False,
            "dropout": 0.4
        }
    
    # Model oluştur
    model = PointNetMultiTask(
        num_object_classes=model_config.get('num_object_classes', 10),
        num_defect_classes=model_config.get('num_defect_classes', 2),
        feature_transform=model_config.get('feature_transform', False),
        dropout=model_config.get('dropout', 0.4)
    ).to(device)
    
    model.load_state_dict(checkpoint['model_state_dict'])
    model.eval()
    
    class_names = get_class_names()
    defect_names = get_defect_names()
    
    # Veri seti oluştur
    dataset = SyntheticPointCloudDataset(num_samples=num_examples * 3, num_points=1024)
    
    print(f"\nModel tahminleri ile {num_examples} örnek görselleştiriliyor...")
    
    shown = 0
    with torch.no_grad():
        for i in range(len(dataset)):
            if shown >= num_examples:
                break
            
            sample = dataset[i]
            points = sample['points'].unsqueeze(0).to(device)
            
            # Tahmin yap
            outputs = model(points)
            _, obj_pred = torch.max(outputs['object_logits'], 1)
            defect_probs = torch.softmax(outputs['defect_logits'], 1)
            _, def_pred = torch.max(outputs['defect_logits'], 1)
            
            obj_true = sample['object_class'].item()
            def_true = sample['defect_status'].item()
            obj_pred_val = obj_pred.item()
            def_pred_val = def_pred.item()
            defect_prob = defect_probs[0, 1].item()
            
            # Renk seç
            color = [1, 0, 0] if def_true == 1 else [0, 1, 0]
            
            # Başlık oluştur
            title = f"Gerçek: {class_names[obj_true]} | Tahmin: {class_names[obj_pred_val]}\n"
            title += f"Kusur: {defect_names[def_true]} | Tahmin: {defect_names[def_pred_val]} ({defect_prob:.2%})"
            
            points_np = sample['points'].numpy()
            visualize_point_cloud(points_np, color=color, title=title)
            
            shown += 1


def main():
    parser = argparse.ArgumentParser(description='3D Nokta Bulutu Görselleştirme')
    parser.add_argument('--mode', type=str, default='examples',
                        choices=['examples', 'class', 'interactive', 'demo'],
                        help='Görselleştirme modu')
    parser.add_argument('--class-id', type=int, default=0,
                        help='Sınıf ID (0-9, sadece class modu için)')
    parser.add_argument('--num-examples', type=int, default=5,
                        help='Örnek sayısı (varsayılan: 5)')
    parser.add_argument('--checkpoint', type=str, default=None,
                        help='Model checkpoint yolu (demo modu için)')
    parser.add_argument('--save-figures', action='store_true',
                        help='Rapora uygun demo görselleri kaydet')
    parser.add_argument('--figure-dir', type=str, default='outputs/figures',
                        help='Görsellerin kaydedileceği dizin')
    
    args = parser.parse_args()
    
    if args.save_figures:
        # Demo görselleri kaydet
        save_demo_figures(checkpoint_path=args.checkpoint, output_dir=args.figure_dir)
    elif args.mode == 'examples':
        generate_and_visualize_examples(num_examples=args.num_examples)
    elif args.mode == 'class':
        if not 0 <= args.class_id <= 9:
            print("Hata: class_id 0-9 arası olmalı!")
            return
        visualize_by_class(args.class_id, num_normal=3, num_defective=3)
    elif args.mode == 'interactive':
        interactive_visualization()
    elif args.mode == 'demo':
        demo_with_predictions(checkpoint_path=args.checkpoint, num_examples=args.num_examples)


if __name__ == "__main__":
    main()
