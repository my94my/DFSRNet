import torch
import torch.nn as nn
import torch.nn.functional as F


class GradReverse(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, alpha):
        ctx.alpha = alpha
        return x.view_as(x)

    @staticmethod
    def backward(ctx, grad_output):
        return grad_output.neg() * ctx.alpha, None


def grad_reverse(x, alpha=1.0):
    return GradReverse.apply(x, alpha)


class ChannelAttention(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.max_pool = nn.AdaptiveMaxPool2d(1)
        reduction = max(1, channels // 2)
        self.shared_mlp = nn.Sequential(
            nn.Conv2d(channels, reduction, 1, bias=False),
            nn.ReLU(inplace=True),
            nn.Conv2d(reduction, channels, 1, bias=False)
        )
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        avg_out = self.shared_mlp(self.avg_pool(x))
        max_out = self.shared_mlp(self.max_pool(x))
        return self.sigmoid(avg_out + max_out)


class SPDModule(nn.Module):
    def __init__(self, num_channels, left_indices, right_indices):
        super().__init__()
        self.ca = ChannelAttention(num_channels)
        self.left_indices = left_indices
        self.right_indices = right_indices

    def forward(self, x):
        weights = self.ca(x)
        x_refined = x * weights

        x_left = x_refined[:, self.left_indices, :, :]
        x_right = x_refined[:, self.right_indices, :, :]


        x_diff = x_left - x_right
        return x_diff


# --- CNN-Transformer 混合特征提取器 ---
class HybridFeatureExtractor(nn.Module):
    def __init__(self, e_half, ts_length):
        super().__init__()
        self.temporal_conv = nn.Conv2d(1, 20, kernel_size=(1, 25), padding=(0, 12))
        self.spatial_conv = nn.Conv2d(20, 40, kernel_size=(e_half, 1), bias=False)
        self.bn = nn.BatchNorm2d(40)
        self.elu = nn.ELU()
        self.dropout = nn.Dropout(0.5)
        self.avg_pool = nn.AvgPool2d(kernel_size=(1, 75), stride=(1, 15))

        self.transformer_attn = nn.MultiheadAttention(embed_dim=40, num_heads=5, batch_first=True)

    def forward(self, x_diff):
        x = x_diff.permute(0, 2, 1, 3)

        # CNN
        x = self.temporal_conv(x)
        x = self.spatial_conv(x)
        x = self.bn(x)
        x = self.elu(x)
        x = self.avg_pool(x)
        x = self.dropout(x)

        B, K, _, T_prime = x.shape
        x_seq = x.squeeze(2).permute(0, 2, 1)

        # Self-Attention
        attn_out, _ = self.transformer_attn(x_seq, x_seq, x_seq)

        return attn_out.reshape(B, -1)


class BDAN_SPD(nn.Module):
    def __init__(self, num_channels, left_indices, right_indices, ts_length, num_classes):
        super().__init__()
        self.num_classes = num_classes

        self.spd = SPDModule(num_channels, left_indices, right_indices)
        self.feature_extractor = HybridFeatureExtractor(len(left_indices), ts_length)

        dummy_in = torch.zeros(1, num_channels, 1, ts_length)
        dummy_feat = self.feature_extractor(self.spd(dummy_in))
        flattened_dim = dummy_feat.shape[1]

        self.task_classifier = nn.Sequential(
            nn.Linear(flattened_dim, 256),
            nn.ReLU(),
            nn.Linear(256, num_classes)
        )

        self.global_domain_disc = nn.Sequential(
            nn.Linear(flattened_dim, 256),
            nn.ReLU(),
            nn.Linear(256, 2)
        )

        self.local_domain_discs = nn.ModuleList([
            nn.Sequential(
                nn.Linear(flattened_dim, 256),
                nn.ReLU(),
                nn.Linear(256, 2)
            ) for _ in range(num_classes)
        ])

    def forward(self, x, alpha=1.0):
        # (Batch, Channels, 1, Time)
        if len(x.shape) == 3:
            x = x.unsqueeze(2)  # (B, C, T) -> (B, C, 1, T)

        x_diff = self.spd(x)
        features = self.feature_extractor(x_diff)

        y_pred = self.task_classifier(features)

        feat_rev = grad_reverse(features, alpha)
        g_domain_pred = self.global_domain_disc(feat_rev)
        l_domain_preds = [local_disc(feat_rev) for local_disc in self.local_domain_discs]

        return y_pred, g_domain_pred, l_domain_preds