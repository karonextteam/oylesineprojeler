"""
Sentetik 3B Geometrik Şekil Üretimi
Bu modül, 10 farklı geometrik şekil için nokta bulutu üretir.
"""

import numpy as np
from typing import Tuple


class SyntheticShapes:
    """Sentetik 3B şekil üretimi sınıfı"""
    
    def __init__(self, num_points: int = 1024, seed: int = 42):
        """
        Args:
            num_points: Her şekil için üretilecek nokta sayısı (varsayılan: 1024)
            seed: Rastgelelik tohumu (tekrarlanabilirlik için)
        """
        self.num_points = num_points
        self.rng = np.random.default_rng(seed)
        np.random.seed(seed)
    
    def generate_box(self, size_range: Tuple[float, float] = (0.5, 1.5)) -> np.ndarray:
        """
        Kutu şekli (BoxPart) için nokta bulutu üretir.
        
        Args:
            size_range: Kutu boyutları için aralık
            
        Returns:
            (num_points, 3) boyutunda nokta koordinatları
        """
        # Rastgele boyutlar
        width = np.random.uniform(*size_range)
        height = np.random.uniform(*size_range)
        depth = np.random.uniform(*size_range)
        
        # Kutu yüzeylerinden nokta örneklemesi
        points = []
        for _ in range(self.num_points):
            # Hangi yüzeyden örnek alınacağını seç
            face = np.random.randint(0, 6)
            
            if face == 0:  # ön yüz
                x = np.random.uniform(-width/2, width/2)
                y = np.random.uniform(-height/2, height/2)
                z = depth/2
            elif face == 1:  # arka yüz
                x = np.random.uniform(-width/2, width/2)
                y = np.random.uniform(-height/2, height/2)
                z = -depth/2
            elif face == 2:  # sol yüz
                x = -width/2
                y = np.random.uniform(-height/2, height/2)
                z = np.random.uniform(-depth/2, depth/2)
            elif face == 3:  # sağ yüz
                x = width/2
                y = np.random.uniform(-height/2, height/2)
                z = np.random.uniform(-depth/2, depth/2)
            elif face == 4:  # üst yüz
                x = np.random.uniform(-width/2, width/2)
                y = height/2
                z = np.random.uniform(-depth/2, depth/2)
            else:  # alt yüz
                x = np.random.uniform(-width/2, width/2)
                y = -height/2
                z = np.random.uniform(-depth/2, depth/2)
            
            points.append([x, y, z])
        
        return np.array(points)
    
    def generate_cylinder(self, radius_range: Tuple[float, float] = (0.3, 0.8),
                         height_range: Tuple[float, float] = (0.8, 1.5)) -> np.ndarray:
        """
        Silindir şekli (CylinderPart) için nokta bulutu üretir.
        
        Args:
            radius_range: Yarıçap aralığı
            height_range: Yükseklik aralığı
            
        Returns:
            (num_points, 3) boyutunda nokta koordinatları
        """
        radius = np.random.uniform(*radius_range)
        height = np.random.uniform(*height_range)
        
        points = []
        for _ in range(self.num_points):
            # Yan yüzey veya üst/alt yüzey seç
            if np.random.random() < 0.8:  # yan yüzey
                theta = np.random.uniform(0, 2 * np.pi)
                y = np.random.uniform(-height/2, height/2)
                x = radius * np.cos(theta)
                z = radius * np.sin(theta)
            else:  # üst veya alt yüzey
                if np.random.random() < 0.5:
                    y = height/2
                else:
                    y = -height/2
                r = np.random.uniform(0, radius)
                theta = np.random.uniform(0, 2 * np.pi)
                x = r * np.cos(theta)
                z = r * np.sin(theta)
            
            points.append([x, y, z])
        
        return np.array(points)
    
    def generate_cone(self, radius_range: Tuple[float, float] = (0.4, 0.9),
                     height_range: Tuple[float, float] = (1.0, 1.8)) -> np.ndarray:
        """
        Koni şekli (ConePart) için nokta bulutu üretir.
        
        Args:
            radius_range: Taban yarıçapı aralığı
            height_range: Yükseklik aralığı
            
        Returns:
            (num_points, 3) boyutunda nokta koordinatları
        """
        radius = np.random.uniform(*radius_range)
        height = np.random.uniform(*height_range)
        
        points = []
        for _ in range(self.num_points):
            # Yan yüzey veya taban seç
            if np.random.random() < 0.85:  # yan yüzey
                theta = np.random.uniform(0, 2 * np.pi)
                # Yükseklik boyunca rastgele nokta
                y = np.random.uniform(-height/2, height/2)
                # Yarıçap yüksekliğe göre değişir
                r = radius * (0.5 - y / height)
                x = r * np.cos(theta)
                z = r * np.sin(theta)
            else:  # taban
                y = -height/2
                r = np.random.uniform(0, radius)
                theta = np.random.uniform(0, 2 * np.pi)
                x = r * np.cos(theta)
                z = r * np.sin(theta)
            
            points.append([x, y, z])
        
        return np.array(points)
    
    def generate_gear_disk(self, outer_radius_range: Tuple[float, float] = (0.6, 1.0),
                          inner_radius: float = 0.2,
                          num_teeth: int = 8) -> np.ndarray:
        """
        Dişli disk şekli (GearDisk) için nokta bulutu üretir.
        
        Args:
            outer_radius_range: Dış yarıçap aralığı
            inner_radius: İç yarıçap
            num_teeth: Diş sayısı
            
        Returns:
            (num_points, 3) boyutunda nokta koordinatları
        """
        outer_radius = np.random.uniform(*outer_radius_range)
        thickness = np.random.uniform(0.1, 0.2)
        
        points = []
        for _ in range(self.num_points):
            theta = np.random.uniform(0, 2 * np.pi)
            
            # Radyal pozisyon (dişli profili)
            r = np.random.uniform(inner_radius, outer_radius)
            
            # Diş profili için modülasyon
            tooth_phase = (theta * num_teeth) % (2 * np.pi)
            if tooth_phase < np.pi / num_teeth:
                # Diş çıkıntısı
                r = r * 1.15
            else:
                # Diş çukuru
                r = r * 0.9
            
            x = r * np.cos(theta)
            z = r * np.sin(theta)
            y = np.random.uniform(-thickness/2, thickness/2)
            
            points.append([x, y, z])
        
        return np.array(points)
    
    def generate_bracket(self, size_range: Tuple[float, float] = (0.8, 1.5)) -> np.ndarray:
        """
        Braket şekli (BracketPart) için nokta bulutu üretir.
        L şeklinde bir braket.
        
        Args:
            size_range: Boyut aralığı
            
        Returns:
            (num_points, 3) boyutunda nokta koordinatları
        """
        size = np.random.uniform(*size_range)
        thickness = size * 0.15
        
        points = []
        for _ in range(self.num_points):
            # L şeklinde braket: dikey ve yatay kollar
            if np.random.random() < 0.5:  # dikey kol
                x = np.random.uniform(-thickness/2, thickness/2)
                y = np.random.uniform(-size/2, size/2)
                z = np.random.uniform(-thickness/2, size/2)
            else:  # yatay kol
                x = np.random.uniform(-thickness/2, size/2)
                y = np.random.uniform(-thickness/2, thickness/2)
                z = np.random.uniform(-thickness/2, thickness/2)
            
            points.append([x, y, z])
        
        return np.array(points)
    
    def generate_pipe(self, outer_radius_range: Tuple[float, float] = (0.4, 0.7),
                     height_range: Tuple[float, float] = (1.0, 1.8)) -> np.ndarray:
        """
        Boru şekli (PipePart) için nokta bulutu üretir.
        İçi boş silindir.
        
        Args:
            outer_radius_range: Dış yarıçap aralığı
            height_range: Yükseklik aralığı
            
        Returns:
            (num_points, 3) boyutunda nokta koordinatları
        """
        outer_radius = np.random.uniform(*outer_radius_range)
        inner_radius = outer_radius * 0.6
        height = np.random.uniform(*height_range)
        
        points = []
        for _ in range(self.num_points):
            theta = np.random.uniform(0, 2 * np.pi)
            y = np.random.uniform(-height/2, height/2)
            
            # İç veya dış yüzey seç
            if np.random.random() < 0.7:  # dış yüzey
                r = outer_radius
            else:  # iç yüzey
                r = inner_radius
            
            x = r * np.cos(theta)
            z = r * np.sin(theta)
            points.append([x, y, z])
        
        return np.array(points)
    
    def generate_ring(self, outer_radius_range: Tuple[float, float] = (0.7, 1.2),
                     thickness_range: Tuple[float, float] = (0.15, 0.35)) -> np.ndarray:
        """
        Halka şekli (RingPart) için nokta bulutu üretir.
        
        Args:
            outer_radius_range: Dış yarıçap aralığı
            thickness_range: Halka kalınlığı aralığı
            
        Returns:
            (num_points, 3) boyutunda nokta koordinatları
        """
        outer_radius = np.random.uniform(*outer_radius_range)
        thickness = np.random.uniform(*thickness_range)
        inner_radius = outer_radius - thickness
        
        points = []
        for _ in range(self.num_points):
            theta = np.random.uniform(0, 2 * np.pi)
            r = np.random.uniform(inner_radius, outer_radius)
            z = np.random.uniform(-0.1, 0.1)
            
            x = r * np.cos(theta)
            y = r * np.sin(theta)
            points.append([x, y, z])
        
        return np.array(points)
    
    def generate_t_joint(self, size_range: Tuple[float, float] = (0.6, 1.2)) -> np.ndarray:
        """
        T bağlantı şekli (TJointPart) için nokta bulutu üretir.
        T profili benzeri geometri.
        
        Args:
            size_range: Boyut aralığı
            
        Returns:
            (num_points, 3) boyutunda nokta koordinatları
        """
        size = np.random.uniform(*size_range)
        thickness = size * 0.12
        
        points = []
        for _ in range(self.num_points):
            rand = np.random.random()
            
            if rand < 0.33:  # dikey kol
                x = np.random.uniform(-thickness/2, thickness/2)
                y = np.random.uniform(-size/2, size/2)
                z = np.random.uniform(-thickness/2, thickness/2)
            elif rand < 0.66:  # yatay kol sol
                x = np.random.uniform(-size/2, 0)
                y = np.random.uniform(-thickness/2, thickness/2)
                z = np.random.uniform(-thickness/2, thickness/2)
            else:  # yatay kol sağ
                x = np.random.uniform(0, size/2)
                y = np.random.uniform(-thickness/2, thickness/2)
                z = np.random.uniform(-thickness/2, thickness/2)
            
            points.append([x, y, z])
        
        return np.array(points)
    
    def generate_l_profile(self, size_range: Tuple[float, float] = (0.8, 1.4)) -> np.ndarray:
        """
        L profil şekli (LProfilePart) için nokta bulutu üretir.
        
        Args:
            size_range: Boyut aralığı
            
        Returns:
            (num_points, 3) boyutunda nokta koordinatları
        """
        size = np.random.uniform(*size_range)
        thickness = size * 0.15
        
        points = []
        for _ in range(self.num_points):
            if np.random.random() < 0.5:  # dikey kol
                x = np.random.uniform(-thickness/2, thickness/2)
                y = np.random.uniform(-size/2, 0)
                z = np.random.uniform(-thickness/2, thickness/2)
            else:  # yatay kol
                x = np.random.uniform(-thickness/2, size/2)
                y = np.random.uniform(-thickness/2, 0)
                z = np.random.uniform(-thickness/2, thickness/2)
            
            points.append([x, y, z])
        
        return np.array(points)
    
    def generate_wheel_like(self, outer_radius_range: Tuple[float, float] = (0.7, 1.1),
                           hub_radius: float = 0.2) -> np.ndarray:
        """
        Tekerlek benzeri şekil (WheelLikePart) için nokta bulutu üretir.
        Disk + merkez boşluğu.
        
        Args:
            outer_radius_range: Dış yarıçap aralığı
            hub_radius: Merkez boşluğu yarıçapı
            
        Returns:
            (num_points, 3) boyutunda nokta koordinatları
        """
        outer_radius = np.random.uniform(*outer_radius_range)
        thickness = np.random.uniform(0.08, 0.15)
        
        points = []
        for _ in range(self.num_points):
            theta = np.random.uniform(0, 2 * np.pi)
            
            # Merkez boşluğu veya dış disk seç
            if np.random.random() < 0.3:  # merkez hub
                r = np.random.uniform(0, hub_radius)
            else:  # dış disk
                r = np.random.uniform(hub_radius, outer_radius)
            
            x = r * np.cos(theta)
            y = r * np.sin(theta)
            z = np.random.uniform(-thickness/2, thickness/2)
            
            points.append([x, y, z])
        
        return np.array(points)
    
    def generate_shape(self, shape_class: int) -> np.ndarray:
        """
        Belirtilen sınıf için şekil üretir.
        
        Args:
            shape_class: Şekil sınıfı (0-9)
                0: BoxPart
                1: CylinderPart
                2: ConePart
                3: GearDisk
                4: BracketPart
                5: PipePart
                6: RingPart
                7: TJointPart
                8: LProfilePart
                9: WheelLikePart
                
        Returns:
            (num_points, 3) boyutunda nokta koordinatları
        """
        if shape_class == 0:
            return self.generate_box()
        elif shape_class == 1:
            return self.generate_cylinder()
        elif shape_class == 2:
            return self.generate_cone()
        elif shape_class == 3:
            return self.generate_gear_disk()
        elif shape_class == 4:
            return self.generate_bracket()
        elif shape_class == 5:
            return self.generate_pipe()
        elif shape_class == 6:
            return self.generate_ring()
        elif shape_class == 7:
            return self.generate_t_joint()
        elif shape_class == 8:
            return self.generate_l_profile()
        elif shape_class == 9:
            return self.generate_wheel_like()
        else:
            raise ValueError(f"Geçersiz şekil sınıfı: {shape_class}. 0-9 arası olmalı.")


if __name__ == "__main__":
    # Test
    generator = SyntheticShapes(num_points=100)
    
    class_names = [
        "BoxPart", "CylinderPart", "ConePart", "GearDisk", "BracketPart",
        "PipePart", "RingPart", "TJointPart", "LProfilePart", "WheelLikePart"
    ]
    
    print("Şekil üretimi testi...")
    for i in range(10):
        points = generator.generate_shape(i)
        print(f"Sınıf {i} ({class_names[i]}): {points.shape}")
