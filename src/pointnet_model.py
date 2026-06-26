"""
PointNet Tabanlı Multi-Task Model
Bu modül, PointNet mimarisini kullanarak hem nesne sınıflandırma
hem de kusur tespiti yapan multi-task modeli içerir.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class TNet(nn.Module):
    """Transformation Network (T-Net)."""

    def __init__(self, k: int = 3):
        super().__init__()
        self.k = k

        self.conv1 = nn.Conv1d(k, 64, 1)
        self.conv2 = nn.Conv1d(64, 128, 1)
        self.conv3 = nn.Conv1d(128, 1024, 1)

        self.fc1 = nn.Linear(1024, 512)
        self.fc2 = nn.Linear(512, 256)
        self.fc3 = nn.Linear(256, k * k)

        self.bn1 = nn.BatchNorm1d(64)
        self.bn2 = nn.BatchNorm1d(128)
        self.bn3 = nn.BatchNorm1d(1024)
        self.bn4 = nn.BatchNorm1d(512)
        self.bn5 = nn.BatchNorm1d(256)

        # T-Net'in eğitime identity dönüşümden başlaması stabiliteyi artırır.
        nn.init.zeros_(self.fc3.weight)
        nn.init.zeros_(self.fc3.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        batch_size = x.size(0)

        x = F.relu(self.bn1(self.conv1(x)))
        x = F.relu(self.bn2(self.conv2(x)))
        x = F.relu(self.bn3(self.conv3(x)))

        x = torch.max(x, 2, keepdim=True)[0]
        x = x.view(batch_size, 1024)

        x = F.relu(self.bn4(self.fc1(x)))
        x = F.relu(self.bn5(self.fc2(x)))
        x = self.fc3(x)

        identity = torch.eye(self.k, device=x.device, dtype=x.dtype).view(1, self.k * self.k)
        identity = identity.repeat(batch_size, 1)
        x = x + identity
        x = x.view(batch_size, self.k, self.k)
        return x


class PointNetEncoder(nn.Module):
    """PointNet encoder: nokta bulutundan küresel özellik çıkarır."""

    def __init__(self, global_feat: bool = True, feature_transform: bool = True):
        super().__init__()
        self.global_feat = global_feat
        self.feature_transform = feature_transform

        self.stn = TNet(k=3)

        self.conv1 = nn.Conv1d(3, 64, 1)
        self.conv2 = nn.Conv1d(64, 128, 1)
        self.conv3 = nn.Conv1d(128, 1024, 1)

        self.bn1 = nn.BatchNorm1d(64)
        self.bn2 = nn.BatchNorm1d(128)
        self.bn3 = nn.BatchNorm1d(1024)

        if self.feature_transform:
            self.fstn = TNet(k=64)

    def forward(self, x: torch.Tensor) -> tuple:
        # Giriş: (B, N, 3)
        batch_size, num_points, _ = x.size()

        x = x.transpose(2, 1)  # (B, 3, N)

        trans = self.stn(x)
        x = x.transpose(2, 1)
        x = torch.bmm(x, trans)
        x = x.transpose(2, 1)

        x = F.relu(self.bn1(self.conv1(x)))

        if self.feature_transform:
            trans_feat = self.fstn(x)
            x = x.transpose(2, 1)
            x = torch.bmm(x, trans_feat)
            x = x.transpose(2, 1)
        else:
            trans_feat = None

        point_feat = F.relu(self.bn2(self.conv2(x)))
        x = self.bn3(self.conv3(point_feat))

        x = torch.max(x, 2, keepdim=True)[0]
        x = x.view(batch_size, 1024)

        if self.global_feat:
            return x, trans, trans_feat

        x = x.view(batch_size, 1024, 1).repeat(1, 1, num_points)
        return torch.cat([x, point_feat], 1), trans, trans_feat


class PointNetMultiTask(nn.Module):
    """Nesne sınıflandırma + kusur tespiti yapan multi-task PointNet modeli."""

    def __init__(
        self,
        num_object_classes: int = 5,
        num_defect_classes: int = 2,
        feature_transform: bool = True,
        dropout: float = 0.4,
    ):
        super().__init__()

        self.encoder = PointNetEncoder(global_feat=True, feature_transform=feature_transform)

        self.object_head = nn.Sequential(
            nn.Linear(1024, 512),
            nn.BatchNorm1d(512),
            nn.ReLU(inplace=True),
            nn.Dropout(p=dropout),
            nn.Linear(512, 256),
            nn.BatchNorm1d(256),
            nn.ReLU(inplace=True),
            nn.Dropout(p=dropout),
            nn.Linear(256, num_object_classes),
        )

        self.defect_head = nn.Sequential(
            nn.Linear(1024, 512),
            nn.BatchNorm1d(512),
            nn.ReLU(inplace=True),
            nn.Dropout(p=dropout),
            nn.Linear(512, 256),
            nn.BatchNorm1d(256),
            nn.ReLU(inplace=True),
            nn.Dropout(p=dropout),
            nn.Linear(256, num_defect_classes),
        )

        self.num_object_classes = num_object_classes
        self.num_defect_classes = num_defect_classes

    def forward(self, x: torch.Tensor) -> dict:
        global_feat, trans, trans_feat = self.encoder(x)
        object_logits = self.object_head(global_feat)
        defect_logits = self.defect_head(global_feat)

        return {
            "object_logits": object_logits,
            "defect_logits": defect_logits,
            "feature_transform": trans_feat,
        }


def feature_transform_regularizer(trans: torch.Tensor) -> torch.Tensor:
    """Özellik dönüşüm matrisi için orthogonality düzenlileştirme loss'u."""
    if trans is None:
        return torch.tensor(0.0, device=None)

    try:
        d = trans.size(1)
        identity = torch.eye(d, device=trans.device, dtype=trans.dtype).unsqueeze(0)
        diff = torch.bmm(trans, trans.transpose(2, 1)) - identity
        loss = torch.mean(torch.norm(diff, dim=(1, 2)))
        
        # NaN/Inf kontrolü
        if torch.isnan(loss) or torch.isinf(loss):
            return torch.tensor(0.0, device=trans.device, dtype=trans.dtype)
        
        return loss
    except Exception:
        return torch.tensor(0.0, device=trans.device if trans is not None else None, dtype=trans.dtype if trans is not None else torch.float32)


if __name__ == "__main__":
    print("PointNet multi-task model testi...")
    model = PointNetMultiTask(
        num_object_classes=10,
        num_defect_classes=2,
        feature_transform=True,
        dropout=0.4,
    )

    x = torch.randn(4, 1024, 3)
    output = model(x)
    print(f"Nesne logitleri şekli: {output['object_logits'].shape}")
    print(f"Kusur logitleri şekli: {output['defect_logits'].shape}")
    total_params = sum(p.numel() for p in model.parameters())
    print(f"Toplam parametre sayısı: {total_params:,}")
