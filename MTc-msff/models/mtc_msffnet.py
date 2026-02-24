import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision.models import densenet121


class WLM(nn.Module):
    """权重学习模块 - 论文 Section 3.2"""

    def __init__(self, num_sources=3):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(num_sources * 64, 64, 3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.AdaptiveAvgPool2d(1)
        )
        self.fc = nn.Sequential(
            nn.Linear(64, num_sources),
            nn.Sigmoid()
        )

    def forward(self, x):
        # x: [B, C*3, H, W]
        b = x.shape[0]
        w = self.conv(x).view(b, -1)
        return self.fc(w)  # 输出每个源的权重


class MTC_MSFFNet(nn.Module):
    def __init__(self, num_classes_task1=3, num_classes_task2=2):
        super().__init__()

        # 论文修改了DenseNet的第一层
        def get_encoder():
            base = densenet121(pretrained=True).features
            # 修改 7x7 为 3x3 卷积
            base[0] = nn.Conv2d(3, 64, kernel_size=3, stride=1, padding=1, bias=False)
            return base

        self.enc1 = get_encoder()  # 原图 + HIP
        self.enc2 = get_encoder()  # 原图 + ERC/GM
        self.enc3 = get_encoder()  # 原图 + GM/ERC

        self.wlm = WLM(3)

        # 任务1 分类头 (CN/MCI/AD)
        self.task1_head = nn.Sequential(
            nn.Linear(1024, 512),
            nn.ReLU(),
            nn.Dropout(0.5),
            nn.Linear(512, num_classes_task1)
        )

        # 任务2 分类头 (sMCI/pMCI)
        self.task2_head = nn.Sequential(
            nn.Linear(1024, 512),
            nn.BatchNorm1d(512),  # 论文提到任务2有BN
            nn.ReLU(),
            nn.Linear(512, num_classes_task2)
        )

    def forward(self, x1, x2, x3):
        # 这里的x1, x2, x3是论文中提到的三组源
        feat1 = self.enc1(x1)
        feat2 = self.enc2(x2)
        feat3 = self.enc3(x3)

        # 获取初级特征用于WLM (这里简化处理，实际可取enc的第一层输出)
        # 权重融合逻辑
        w = self.wlm(torch.cat([feat1[:, :64, :, :], feat2[:, :64, :, :], feat3[:, :64, :, :]], dim=1))

        # 加权融合
        f_fusion = w[:, 0].view(-1, 1, 1, 1) * feat1 + w[:, 1].view(-1, 1, 1, 1) * feat2 + w[:, 2].view(-1, 1, 1,
                                                                                                        1) * feat3

        pooled = F.adaptive_avg_pool2d(f_fusion, (1, 1)).flatten(1)

        return self.task1_head(pooled), self.task2_head(pooled)