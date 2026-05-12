import torch
import torch.nn as nn
import torch.nn.functional as F


def compute_kl_loss(p, q):

    p_loss = F.kl_div(F.log_softmax(p, dim=-1), F.softmax(q, dim=-1), reduction='none')
    q_loss = F.kl_div(F.log_softmax(q, dim=-1), F.softmax(p, dim=-1), reduction='none')

    p_loss = p_loss.sum(dim=-1).mean()
    q_loss = q_loss.sum(dim=-1).mean()

    return (p_loss + q_loss) / 2


def r_drop_loss(logits1, logits2, target, alpha=0.4):

    ce_loss1 = F.cross_entropy(logits1, target)
    ce_loss2 = F.cross_entropy(logits2, target)
    ce_loss = (ce_loss1 + ce_loss2) / 2

    kl_loss = compute_kl_loss(logits1, logits2)

    return ce_loss + alpha * kl_loss

class SEBlock(nn.Module):

    def __init__(self, channel, reduction=2):
        super(SEBlock, self).__init__()
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Sequential(
            nn.Conv2d(channel, channel // reduction, kernel_size=1, bias=False),
            nn.ReLU(inplace=True),
            nn.Conv2d(channel // reduction, channel, kernel_size=1, bias=False),
            nn.Sigmoid()
        )

    def forward(self, x):
        y = self.avg_pool(x)
        y = self.fc(y)
        return x * y


class MFANet(nn.Module):
    def __init__(self, n_bands, n_channels, n_times, n_classes,
                 F_T=8, D=2, K_T=31, K_s=3, r=2):
        super(MFANet, self).__init__()

        self.freq_attention = nn.Conv2d(n_bands, 1, kernel_size=(1, 1))

        self.local_spatial_attention = nn.Conv2d(1, 1, kernel_size=(K_s, 1), padding='same')

        self.temp_conv = nn.Conv2d(1, F_T, kernel_size=(1, K_T), padding='same')
        self.bn1 = nn.BatchNorm2d(F_T)

        self.depthwise_conv = nn.Conv2d(F_T, D * F_T, kernel_size=(n_channels, 1), groups=F_T, bias=False)
        self.bn2 = nn.BatchNorm2d(D * F_T)
        self.avg_pool1 = nn.AvgPool2d((1, 4))
        self.dropout1 = nn.Dropout(p=0.5)

        self.se_block = SEBlock(D * F_T, reduction=r)

        self.separable_depthwise = nn.Conv2d(D * F_T, D * F_T, kernel_size=(1, 25), padding='same', groups=D * F_T,
                                             bias=False)
        self.separable_pointwise = nn.Conv2d(D * F_T, D * F_T, kernel_size=(1, 1), bias=False)
        self.bn3 = nn.BatchNorm2d(D * F_T)
        self.avg_pool2 = nn.AvgPool2d((1, 8))
        self.dropout2 = nn.Dropout(p=0.5)

        out_time_points = n_times // 4 // 8
        self.classifier = nn.Conv2d(D * F_T, n_classes, kernel_size=(1, out_time_points))

    def forward(self, x):
        x = self.freq_attention(x)

        x = self.local_spatial_attention

        x = self.temp_conv(x)
        x = self.bn1(x)
        x = self.depthwise_conv(x)
        x = self.bn2(x)
        x = F.elu(x)
        x = self.avg_pool1(x)
        x = self.dropout1(x)

        x = self.se_block(x)

        x = self.separable_depthwise(x)
        x = self.separable_pointwise(x)
        x = self.bn3(x)
        x = F.elu(x)
        x = self.avg_pool2(x)
        x = self.dropout2(x)

        x = self.classifier(x)
        x = x.view(x.size(0), -1)
        return x

