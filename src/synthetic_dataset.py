"""
Sentetik Veri Seti Oluşturma
Bu modül, normal ve kusurlu 3B nokta bulutları için dengeli ve tekrarlanabilir veri seti oluşturur.

Temel amaç:
- Nesne sınıflarını dengeli üretmek
- Normal / kusurlu örnek oranını dengeli tutmak
- Kusur tiplerini dengeli dağıtmak
- Çok hafif ve öğrenilmesi zor anomalileri azaltmak
- Eğitim setinde kontrollü augmentation uygulamak
"""

from __future__ import annotations

import random
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

from synthetic_shapes import SyntheticShapes


class SyntheticPointCloudDataset(Dataset):
    """Sentetik nokta bulutu veri seti sınıfı."""

    CLASS_NAMES = [
        "BoxPart", "CylinderPart", "ConePart", "GearDisk", "BracketPart",
        "PipePart", "RingPart", "TJointPart", "LProfilePart", "WheelLikePart"
    ]
    DEFECT_TYPES = [
        "missing_part", "deformation", "local_noise", "scale_distortion",
        "surface_bump", "surface_dent", "hole_defect", "edge_damage",
        "warped_axis", "partial_collapse"
    ]

    def __init__(
        self,
        num_samples: int = 1000,
        num_points: int = 1024,
        defect_ratio: float = 0.5,
        split: str = "train",
        seed: int = 42,
        augment: bool = False,
    ):
        """
        Args:
            num_samples: Toplam örnek sayısı.
            num_points: Her örnek için nokta sayısı.
            defect_ratio: Kusurlu örnek oranı (0.5 = %50 kusurlu).
            split: train, val veya test.
            seed: Veri üretimi için sabit rastgelelik tohumu.
            augment: Eğitim sırasında hafif augmentation uygulanıp uygulanmayacağı.
        """
        self.num_samples = int(num_samples)
        self.num_points = int(num_points)
        self.defect_ratio = float(defect_ratio)
        self.split = split
        self.seed = int(seed)
        self.augment = bool(augment)

        # Split bazlı seed ile train/val/test setleri farklı ama tekrarlanabilir üretilir.
        split_offset = {"train": 0, "val": 10_000, "test": 20_000}.get(split, 30_000)
        self.rng = np.random.default_rng(self.seed + split_offset)
        self.py_rng = random.Random(self.seed + split_offset)
        self.shape_generator = SyntheticShapes(num_points=self.num_points, seed=self.seed + split_offset)

        self.data = self._generate_dataset()

    def _generate_dataset(self) -> List[Dict]:
        """Dengeli ve tekrarlanabilir veri seti oluşturur."""
        data: List[Dict] = []

        num_classes = len(self.CLASS_NAMES)
        num_defect_types = len(self.DEFECT_TYPES)

        for idx in range(self.num_samples):
            # Sınıflar round-robin dağıtılır; böylece veri seti sınıf açısından dengeli kalır.
            object_class = idx % num_classes

            # Normal/kusurlu durum kontrollü dağıtılır.
            is_defective = self.rng.random() < self.defect_ratio
            defect_status = 1 if is_defective else 0

            points = self.shape_generator.generate_shape(object_class).astype(np.float32)

            defect_type = "normal"
            if is_defective:
                # Kusur tipleri de dengeli dönsün diye idx kullanılır.
                defect_type = self.DEFECT_TYPES[(idx // num_classes) % num_defect_types]
                points = self._apply_defect(points, defect_type)

            points = self._normalize_points(points)

            data.append(
                {
                    "points": torch.tensor(points, dtype=torch.float32),
                    "object_class": torch.tensor(object_class, dtype=torch.long),
                    "defect_status": torch.tensor(defect_status, dtype=torch.long),
                    "defect_type": defect_type,
                }
            )

        # Sıralı sınıf dağılımını kırmak için deterministik shuffle.
        self.py_rng.shuffle(data)
        return data

    def _apply_defect(self, points: np.ndarray, defect_type: str) -> np.ndarray:
        """Verilen kusur tipini nokta bulutuna uygular."""
        if defect_type == "missing_part":
            return self._apply_missing_part(points, missing_ratio=0.25)
        elif defect_type == "deformation":
            return self._apply_deformation(points, severity=0.35)
        elif defect_type == "local_noise":
            return self._apply_local_noise(points, noise_std=0.10, affected_ratio=0.35)
        elif defect_type == "scale_distortion":
            return self._apply_scale_distortion(points, distortion_range=(0.55, 1.55))
        elif defect_type == "surface_bump":
            return self._apply_surface_bump(points, bump_height=0.15, bump_ratio=0.20)
        elif defect_type == "surface_dent":
            return self._apply_surface_dent(points, dent_depth=0.12, dent_ratio=0.15)
        elif defect_type == "hole_defect":
            return self._apply_hole_defect(points, hole_ratio=0.30)
        elif defect_type == "edge_damage":
            return self._apply_edge_damage(points, damage_ratio=0.25)
        elif defect_type == "warped_axis":
            return self._apply_warped_axis(points, warp_severity=0.40)
        elif defect_type == "partial_collapse":
            return self._apply_partial_collapse(points, collapse_ratio=0.35)
        return points

    def _resample_to_num_points(self, points: np.ndarray) -> np.ndarray:
        """Nokta sayısını her durumda self.num_points değerine sabitler."""
        if len(points) == 0:
            return np.zeros((self.num_points, 3), dtype=np.float32)

        if len(points) < self.num_points:
            extra_indices = self.rng.choice(len(points), self.num_points - len(points), replace=True)
            points = np.vstack([points, points[extra_indices]])
        elif len(points) > self.num_points:
            keep_indices = self.rng.choice(len(points), self.num_points, replace=False)
            points = points[keep_indices]
        return points.astype(np.float32)

    def _apply_missing_part(self, points: np.ndarray, missing_ratio: float = 0.25) -> np.ndarray:
        """Nokta bulutunun lokal bir bölgesini kaldırır."""
        center = points[self.rng.integers(0, len(points))]
        distances = np.linalg.norm(points - center, axis=1)
        threshold = np.percentile(distances, missing_ratio * 100)
        points_filtered = points[distances > threshold]
        return self._resample_to_num_points(points_filtered)

    def _apply_deformation(self, points: np.ndarray, severity: float = 0.28) -> np.ndarray:
        """Nokta bulutunda lokal/geometrik deformasyon oluşturur."""
        points_deformed = points.copy()
        axis = int(self.rng.integers(0, 3))
        secondary_axis = (axis + 1) % 3
        coords = points_deformed[:, axis]
        # Daha belirgin ve öğrenilebilir bükülme.
        offsets = severity * np.sin(coords * np.pi * 2.5)
        points_deformed[:, secondary_axis] += offsets.astype(np.float32)
        return points_deformed.astype(np.float32)

    def _apply_local_noise(
        self,
        points: np.ndarray,
        noise_std: float = 0.09,
        affected_ratio: float = 0.40,
    ) -> np.ndarray:
        """Noktaların seçili bir bölümüne lokal gürültü ekler."""
        points_noisy = points.copy()
        num_affected = max(1, int(len(points) * affected_ratio))
        affected_indices = self.rng.choice(len(points), num_affected, replace=False)
        noise = self.rng.normal(0, noise_std, size=(num_affected, 3)).astype(np.float32)
        points_noisy[affected_indices] += noise
        return points_noisy.astype(np.float32)

    def _apply_scale_distortion(
        self,
        points: np.ndarray,
        distortion_range: Tuple[float, float] = (0.55, 1.55),
    ) -> np.ndarray:
        """Nesnede eksen bazlı ölçek bozulması oluşturur."""
        points_scaled = points.copy()
        # En az bir eksende belirgin bozulma olsun.
        axis = int(self.rng.integers(0, 3))
        scale_factors = np.ones(3, dtype=np.float32)
        scale_factors[axis] = self.rng.uniform(*distortion_range)
        other_axes = [i for i in range(3) if i != axis]
        for ax in other_axes:
            scale_factors[ax] = self.rng.uniform(0.85, 1.15)
        return (points_scaled * scale_factors).astype(np.float32)
    
    def _apply_surface_bump(self, points: np.ndarray, bump_height: float = 0.15,
                           bump_ratio: float = 0.20) -> np.ndarray:
        """Yüzeyde çıkıntı oluşturur."""
        points_bumped = points.copy()
        num_bumped = max(1, int(len(points) * bump_ratio))
        bumped_indices = self.rng.choice(len(points), num_bumped, replace=False)
        # Rastgele bir yönde çıkıntı
        direction = self.rng.normal(0, 1, size=3)
        direction = direction / (np.linalg.norm(direction) + 1e-8)
        points_bumped[bumped_indices] += direction * bump_height
        return points_bumped.astype(np.float32)
    
    def _apply_surface_dent(self, points: np.ndarray, dent_depth: float = 0.12,
                           dent_ratio: float = 0.15) -> np.ndarray:
        """Yüzeyde çukur oluşturur."""
        points_dented = points.copy()
        num_dented = max(1, int(len(points) * dent_ratio))
        dented_indices = self.rng.choice(len(points), num_dented, replace=False)
        # Rastgele bir yönde çukur (negatif)
        direction = self.rng.normal(0, 1, size=3)
        direction = direction / (np.linalg.norm(direction) + 1e-8)
        points_dented[dented_indices] -= direction * dent_depth
        return points_dented.astype(np.float32)
    
    def _apply_hole_defect(self, points: np.ndarray, hole_ratio: float = 0.30) -> np.ndarray:
        """Nesne yüzeyinde delik oluşturur."""
        center = points[self.rng.integers(0, len(points))]
        distances = np.linalg.norm(points - center, axis=1)
        threshold = np.percentile(distances, hole_ratio * 100)
        points_holed = points[distances > threshold]
        return self._resample_to_num_points(points_holed)
    
    def _apply_edge_damage(self, points: np.ndarray, damage_ratio: float = 0.25) -> np.ndarray:
        """Kenar hasarı oluşturur."""
        points_damaged = points.copy()
        num_damaged = max(1, int(len(points) * damage_ratio))
        damaged_indices = self.rng.choice(len(points), num_damaged, replace=False)
        # Kenar noktalarına gürültü ekle
        noise = self.rng.normal(0, 0.08, size=(num_damaged, 3)).astype(np.float32)
        points_damaged[damaged_indices] += noise
        return points_damaged.astype(np.float32)
    
    def _apply_warped_axis(self, points: np.ndarray, warp_severity: float = 0.40) -> np.ndarray:
        """Eksen bozulması oluşturur."""
        points_warped = points.copy()
        axis = int(self.rng.integers(0, 3))
        coords = points_warped[:, axis]
        # Sinüsoidal bozulma
        offsets = warp_severity * np.sin(coords * np.pi * 3.0)
        secondary_axis = (axis + 1) % 3
        points_warped[:, secondary_axis] += offsets.astype(np.float32)
        return points_warped.astype(np.float32)
    
    def _apply_partial_collapse(self, points: np.ndarray, collapse_ratio: float = 0.35) -> np.ndarray:
        """Kısmi çöküş oluşturur."""
        points_collapsed = points.copy()
        num_collapsed = max(1, int(len(points) * collapse_ratio))
        collapsed_indices = self.rng.choice(len(points), num_collapsed, replace=False)
        # Noktaları merkeze doğru çek
        centroid = np.mean(points, axis=0)
        direction = centroid - points_collapsed[collapsed_indices]
        points_collapsed[collapsed_indices] += direction * 0.5
        return points_collapsed.astype(np.float32)

    def _normalize_points(self, points: np.ndarray) -> np.ndarray:
        """Nokta bulutunu merkeze taşır ve birim küre içine ölçekler."""
        points = points.astype(np.float32)
        centroid = np.mean(points, axis=0)
        points_centered = points - centroid
        max_dist = np.max(np.linalg.norm(points_centered, axis=1))
        if max_dist > 1e-8:
            points_centered = points_centered / max_dist
        return points_centered.astype(np.float32)

    def _augment_points(self, points: np.ndarray) -> np.ndarray:
        """Eğitim seti için hafif ve kontrollü augmentation uygular."""
        # Z ekseni etrafında küçük rastgele döndürme.
        angle = self.rng.uniform(-np.pi, np.pi)
        cos_a, sin_a = np.cos(angle), np.sin(angle)
        rot = np.array(
            [[cos_a, -sin_a, 0.0], [sin_a, cos_a, 0.0], [0.0, 0.0, 1.0]],
            dtype=np.float32,
        )
        points = points @ rot.T

        # Hafif jitter. Kusur sinyalini boğmamak için küçük tutuldu.
        jitter = self.rng.normal(0, 0.006, size=points.shape).astype(np.float32)
        jitter = np.clip(jitter, -0.02, 0.02)
        points = points + jitter
        return points.astype(np.float32)

    def __len__(self) -> int:
        return len(self.data)

    def __getitem__(self, idx: int) -> Dict:
        sample = self.data[idx]
        points = sample["points"].clone().numpy()

        if self.augment and self.split == "train":
            points = self._augment_points(points)

        return {
            "points": torch.tensor(points, dtype=torch.float32),
            "object_class": sample["object_class"].clone(),
            "defect_status": sample["defect_status"].clone(),
            "defect_type": sample["defect_type"],
            "object_name": self.CLASS_NAMES[sample["object_class"].item()],
        }


def create_dataloaders(
    batch_size: int = 32,
    num_train_samples: int = 5000,
    num_val_samples: int = 1500,
    num_test_samples: int = 1000,
    num_points: int = 1024,
    seed: int = 42,
    augment_train: bool = True,
) -> Tuple[Optional[DataLoader], Optional[DataLoader], Optional[DataLoader]]:
    """
    Eğitim, doğrulama ve test veri yükleyicilerini oluşturur.
    
    Eğer num_train_samples, num_val_samples veya num_test_samples 0 ise,
    ilgili loader None döner.
    """
    generator = torch.Generator()
    generator.manual_seed(seed)

    # Eğitim veri yükleyicisi
    train_loader = None
    if num_train_samples and num_train_samples > 0:
        train_dataset = SyntheticPointCloudDataset(
            num_samples=num_train_samples,
            num_points=num_points,
            defect_ratio=0.5,
            split="train",
            seed=seed,
            augment=augment_train,
        )
        train_loader = DataLoader(
            train_dataset,
            batch_size=batch_size,
            shuffle=True,
            num_workers=0,
            pin_memory=torch.cuda.is_available(),
            generator=generator,
        )

    # Doğrulama veri yükleyicisi
    val_loader = None
    if num_val_samples and num_val_samples > 0:
        val_dataset = SyntheticPointCloudDataset(
            num_samples=num_val_samples,
            num_points=num_points,
            defect_ratio=0.5,
            split="val",
            seed=seed,
            augment=False,
        )
        val_loader = DataLoader(
            val_dataset,
            batch_size=batch_size,
            shuffle=False,
            num_workers=0,
            pin_memory=torch.cuda.is_available(),
        )

    # Test veri yükleyicisi
    test_loader = None
    if num_test_samples and num_test_samples > 0:
        test_dataset = SyntheticPointCloudDataset(
            num_samples=num_test_samples,
            num_points=num_points,
            defect_ratio=0.5,
            split="test",
            seed=seed,
            augment=False,
        )
        test_loader = DataLoader(
            test_dataset,
            batch_size=batch_size,
            shuffle=False,
            num_workers=0,
            pin_memory=torch.cuda.is_available(),
        )

    return train_loader, val_loader, test_loader


if __name__ == "__main__":
    print("Veri seti oluşturma testi...")
    train_loader, val_loader, test_loader = create_dataloaders(
        batch_size=4,
        num_train_samples=100,
        num_val_samples=20,
        num_test_samples=20,
        seed=42,
    )

    if train_loader is not None:
        print(f"Eğitim batch sayısı: {len(train_loader)}")
    else:
        print("Eğitim veri yükleyicisi: None")
    
    if val_loader is not None:
        print(f"Doğrulama batch sayısı: {len(val_loader)}")
    else:
        print("Doğrulama veri yükleyicisi: None")
    
    if test_loader is not None:
        print(f"Test batch sayısı: {len(test_loader)}")
    else:
        print("Test veri yükleyicisi: None")

    if train_loader is not None:
        batch = next(iter(train_loader))
        print(f"Nokta şekli: {batch['points'].shape}")
        print(f"Nesne sınıfı şekli: {batch['object_class'].shape}")
        print(f"Kusur durumu şekli: {batch['defect_status'].shape}")
