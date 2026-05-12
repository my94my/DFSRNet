import math

import numpy as np
import torch
import torch.nn as nn

from time import time

from ptflops import get_model_complexity_info

from model.layers import Conv2dWithConstraint


def get_frequency_modes(seq_len, modes, mode_select_method='random'):
    modes = min(modes, seq_len // 2)
    if mode_select_method == 'random':
        # index = list(range(0, seq_len // 2))
        # np.random.shuffle(index)
        # index = index[:modes]
        index = np.random.choice(seq_len // 2, modes, replace=False)
    elif mode_select_method == 'segmented_random':
        # Divide the frequency range into `modes` segments
        segments = np.array_split(np.arange(seq_len // 2), modes)
        # Randomly select one frequency from each segment
        index = [np.random.choice(segment) for segment in segments]
    else:
        # index = list(range(0, modes))
        index = np.arange(modes)
    index.sort()
    return index


class FA(nn.Module):
    def __init__(self):
        super(FA, self).__init__()
        # 频域加权
        self.seq_len = 750
        modes = 64
        self.radio = 1
        mode_select_method = 'random'
        # get modes on frequency domain
        self.index = get_frequency_modes(self.seq_len, modes=modes, mode_select_method=mode_select_method)
        # Define weights for each frequency mode group
        self.fweights_size = [min(modes, math.ceil(len(self.index) / self.radio)) + 1, 1]

        self.fweights = nn.Parameter(torch.zeros(self.fweights_size),
                                     requires_grad=True)
        self.fweights_im = nn.Parameter(torch.zeros(self.fweights_size),
                                        requires_grad=True)
        self.dropout = nn.Dropout(p=0.3)

    # Complex multiplication
    def compl_mul1d(self, input, weights, i):
        # (batch, in_channel, x ), (in_channel, out_channel, x) -> (batch, out_channel, x)
        mixup_rate = 0.2
        weight = weights[i].unsqueeze(-1).unsqueeze(-1)
        if i == 0:
            all_weight = weight
        elif i == self.fweights_size[0] - 1:
            all_weight = weight + mixup_rate * weights[i - 1].unsqueeze(-1).unsqueeze(-1)
        else:
            all_weight = weight + mixup_rate * weights[i + 1].unsqueeze(-1).unsqueeze(-1)
        return input * all_weight

    def forward(self, x_real, x_imag):
        B, E = x_real.shape[:2]
        # Perform Fourier neural operations
        out_ft_re = torch.zeros(B, E, self.seq_len // 2 + 1, device=x_real.device)
        out_ft_im = torch.zeros(B, E, self.seq_len // 2 + 1, device=x_imag.device)
        for wi, i in enumerate(self.index):
            if wi == 0:
                out_ft_re[:, :, wi] = self.compl_mul1d(x_real[:, :, i], self.fweights, 0)
                out_ft_im[:, :, wi] = self.compl_mul1d(x_imag[:, :, i], self.fweights_im, 0)
            else:
                out_ft_re[:, :, wi] = self.compl_mul1d(x_real[:, :, i], self.fweights, int(wi / self.radio) + 1)
                out_ft_im[:, :, wi] = self.compl_mul1d(x_imag[:, :, i], self.fweights_im, int(wi / self.radio) + 1)
        self.fweights.data = torch.renorm(
            self.fweights.data, p=2, dim=0, maxnorm=1)

        self.fweights_im.data = torch.renorm(
            self.fweights.data, p=2, dim=0, maxnorm=1)
        x_ft = torch.complex(x_real + out_ft_re, x_imag + out_ft_im)
        # Return to time domain
        x = torch.fft.irfftn(x_ft, s=self.seq_len, dim=2, norm='ortho')
        return x


class EEGDepthAware(nn.Module):
    def __init__(self, W, C, k=5):
        super(EEGDepthAware, self).__init__()
        self.C = C
        self.adaptive_pool = nn.AdaptiveAvgPool2d((1, W))
        self.conv = nn.Conv2d(1, 1, kernel_size=(k, 1), padding=(k // 2, 0), bias=True)  # original kernel k
        self.softmax = nn.Softmax(dim=-2)

    def forward(self, x):
        x_pool = self.adaptive_pool(x)
        x_transpose = x_pool.transpose(-2, -3)
        y = self.conv(x_transpose)
        y = self.softmax(y)
        y = y.transpose(-2, -3)
        return y * self.C * x

class FFT_Based_Refactor(nn.Module):
    def __init__(self, k=2):
        super(FFT_Based_Refactor, self).__init__()
        self.k = k
        self.top_list = None

    def forward(self, x):
        if self.top_list is None or 1:
            # [B, T, C]
            xf = torch.fft.rfft(x, dim=1)
            # find period by amplitudes
            frequency_list = abs(xf).mean(0).mean(-1)
            # 排除直流分量
            frequency_list[0] = 0
            value, top_list = torch.topk(frequency_list, self.k)
            top_list = top_list.detach().cpu().numpy()
            # top_list = np.array([2])
            n = top_list.shape[0]
            for i in range(n-1,0,-1):
                top_list[i]=top_list[i-1]
            top_list[0]=1
            self.top_list = top_list
            # print(self.top_list)
        else:
            xf = torch.fft.rfft(x, dim=1)
        # top_list = np.array([1])
        period = x.shape[1] // self.top_list
        # self.draw(frequency_list)
        # print(period)
        return period,abs(xf).mean(-1)[:, self.top_list]

class Multi_periodicity_Inception(nn.Module):
    def __init__(self, in_channels, out_channels, num_kernels=6, init_weight=True):
        super(Multi_periodicity_Inception, self).__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.num_kernels = num_kernels

        kernels = []
        for i in range(self.num_kernels):
            kernels.append(nn.Conv2d(in_channels, out_channels, kernel_size=2 * i + 1, padding=i, groups=in_channels))
        kernels.append(nn.AvgPool2d(kernel_size=(3, 3),padding=(1, 1)))

        self.kernels = nn.ModuleList(kernels)
        if init_weight:
            self._initialize_weights()

    def _initialize_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)

    def forward(self, x):
        res_list = []
        for i in range(self.num_kernels):
            res_list.append(self.kernels[i](x))
        res = torch.stack(res_list, dim=-1).mean(-1)
        return res


class TPI(nn.Module):
    def __init__(self,F2,num_kernel, seq_len):
        super(TPI, self).__init__()
        self.seq_len = seq_len
        self.k = 3
        self.fft_get_p = FFT_Based_Refactor(self.k)
        self.d_model = F2
        self.conv = nn.Sequential(
            Multi_periodicity_Inception(self.d_model, self.d_model,
                                        num_kernels=num_kernel),
            nn.GELU(),
            Multi_periodicity_Inception(self.d_model, self.d_model,
                                        num_kernels=num_kernel)
        )

    def forward(self, x):
        B, T, N = x.size()
        period_list, period_weight = self.fft_get_p(x)
        # print(period_list)
        res = []
        for i in range(self.k):
            period = period_list[i]
            # padding
            if self.seq_len % period != 0:
                length = ((self.seq_len // period) + 1) * period
                padding = torch.zeros([x.shape[0], (length - self.seq_len), x.shape[2]]).to(x.device)
                out = torch.cat([x, padding], dim=1)
            else:
                length = self.seq_len
                out = x
            # reshape
            out = out.reshape(B, length // period, period,
                              N).permute(0, 3, 1, 2).contiguous()
            # 2D conv: from 1d Variation to 2d Variation
            out = self.conv(out)
            # reshape back
            out = out.permute(0, 2, 3, 1).reshape(B, -1, N)
            res.append(out[:, :self.seq_len, :])
        res = torch.stack(res, dim=-1)
        # adaptive aggregation
        period_weight = nn.functional.softmax(period_weight, dim=1)
        period_weight = period_weight.unsqueeze(
            1).unsqueeze(1).repeat(1, T, N, 1)
        res = torch.sum(res * period_weight, -1)
        # residual connection
        res = res + x
        return res


class ADFCNN(nn.Module):
    def __init__(self, num_channels: int, F1=8, D1=1, D2=2, pool_mode='mean', drop_out=0.25):
        super(ADFCNN, self).__init__()

        pooling_layer = dict(max=nn.MaxPool2d, mean=nn.AvgPool2d)[pool_mode]

        F2 = F1 * D1

        # Spectral
        self.spectral_1 = nn.Sequential(
            Conv2dWithConstraint(1, F1, kernel_size=[1, 125], padding='same', max_norm=2.),
            nn.BatchNorm2d(F1),
        )
        self.spectral_2 = nn.Sequential(
            Conv2dWithConstraint(1, F1, kernel_size=[1, 30], padding='same', max_norm=2.),
            nn.BatchNorm2d(F1),
        )

        # Spatial
        self.spatial_1 = nn.Sequential(
            Conv2dWithConstraint(F2, F2, (num_channels, 1), padding=0, groups=F2, bias=False, max_norm=2.),
            nn.BatchNorm2d(F2),
            nn.ELU(),
            nn.Dropout(drop_out),
            Conv2dWithConstraint(F2, F2, kernel_size=(1, 1), padding='valid',
                                 max_norm=2.),
            nn.BatchNorm2d(F2),
            nn.ELU(),
            pooling_layer((1, 26), stride=26),
            nn.Dropout(drop_out),
        )

        self.spatial_2 = nn.Sequential(
            Conv2dWithConstraint(F2, F2, kernel_size=(num_channels, 1), padding='valid',
                                 max_norm=2.),
            nn.BatchNorm2d(F2),
            ActSquare(),
            pooling_layer((1, 75), stride=25),
            ActLog(),
            nn.Dropout(drop_out),

        )

        self.layer_norm = nn.LayerNorm(F2)
        self.tpi = nn.ModuleList([TPI(F2, 4, 28),] * 2)

        self.drop = nn.Dropout(drop_out)
        self.w_q = nn.Linear(F2, F2)
        self.w_k = nn.Linear(F2, F2)
        self.w_v = nn.Linear(F2, F2)

    def forward(self, x):
        x_1 = self.spectral_1(x)
        x_2 = self.spectral_2(x)
        # x_3 = self.spectral_3(x)

        x_filter_1 = self.spatial_1(x_1)
        x_filter_2 = self.spatial_2(x_2)

        # x_filter_3 = self.spatial_3(x_3)
        # x_filter_3 = self.depth_seqarable_conv(x_filter_3)
        # x_filter_3 = self.depth_aware_conv(x_filter_3)
        # x_filter_3 = x_filter_3.squeeze(2)  # NCW
        # x_filter_3 = x_filter_3.permute(0, 2, 1)
        # x_filter_3 = self.tpi(x_filter_3)
        #
        # x_filter_3 = x_filter_3.permute(0, 2, 1)
        # x_filter_3 = x_filter_3.unsqueeze(2)
        x = x_filter_1.squeeze(2)  # NCW
        x = x.permute(0, 2, 1)
        x = self.layer_norm(self.tpi[0](x))
        x = x.permute(0, 2, 1)
        x_filter_1 = x.unsqueeze(2)

        x = x_filter_2.squeeze(2)  # NCW
        x = x.permute(0, 2, 1)
        x = self.layer_norm(self.tpi[1](x))
        x = x.permute(0, 2, 1)
        x_filter_2 = x.unsqueeze(2)
        # B2, C2, H2, W2 = x_filter_3.shape
        # x_filter_3 = x_filter_3.reshape(B2, C2 // 2, H2 * 2, W2)
        # x_noattention = torch.cat((x_noattention, x_filter_3), 3)

        x_noattention = torch.cat((x_filter_1, x_filter_2), 2)
        # x_noattention = x_filter_1
        B2, C2, H2, W2 = x_noattention.shape

        x_attention = x_noattention.reshape(B2, C2, H2 * W2).permute(0, 2, 1)  #### the last one is channel

        B, N, C = x_attention.shape

        q = self.w_q(x_attention).permute(0, 2, 1)
        k = self.w_k(x_attention).permute(0, 2, 1)
        v = self.w_v(x_attention).permute(0, 2, 1)
        q = torch.nn.functional.normalize(q, dim=-1)
        k = torch.nn.functional.normalize(k, dim=-1)
        d_k = q.size(-1)
        attn = (q @ k.transpose(-2, -1)) / math.sqrt(d_k)
        # -------------------
        attn = attn.softmax(dim=-1)

        x = (attn @ v).reshape(B, N, C)

        x_attention = x_attention + self.drop(x)
        x_attention = x_attention.reshape(B2, H2, W2, C2).permute(0, 3, 1, 2)
        x = self.drop(x_attention)
        return x


class classifier(nn.Module):
    def __init__(self, num_classes):
        super(classifier, self).__init__()

        self.dense = nn.Sequential(
            nn.Conv2d(8, num_classes, (2, 28)),
            nn.LogSoftmax(dim=1)
        )

    def forward(self, x):
        x = self.dense(x)
        x = torch.squeeze(x, 3)
        x = torch.squeeze(x, 2)
        return x


class Net(nn.Module):
    def __init__(self,
                 num_classes: int,
                 num_channels: int):
        super(Net, self).__init__()
        self.fa = FA()
        self.backbone = ADFCNN(num_channels=num_channels)

        self.classifier = classifier(num_classes)

    def forward(self, x_real, x_imag):
        x = self.fa(x_real, x_imag)
        if len(x.shape) != 4:
            x = torch.unsqueeze(x, 1)
        x = self.backbone(x)
        x = self.classifier(x)
        return x


def get_model(args):
    model = Net(num_classes=args.num_classes,
                num_channels=args.num_channels)

    return model


class ActSquare(nn.Module):
    def __init__(self):
        super(ActSquare, self).__init__()
        pass

    def forward(self, x):
        return torch.square(x)


class ActLog(nn.Module):
    def __init__(self, eps=1e-06):
        super(ActLog, self).__init__()
        self.eps = eps

    def forward(self, x):
        return torch.log(torch.clamp(x, min=self.eps))

if __name__ == "__main__":
    inp = torch.rand(1, 1, 22, 750)
    model = ADFCNN(4)
    t1 = time()
    out = model(inp)
    print(time()-t1)
    print(out.shape)
    model.eval()

    # 2. 计算FLOPs和参数量
    flops, params = get_model_complexity_info(
        model,
        (1, 22, 750),  # 输入形状 (通道数, 高度, 宽度)
        as_strings=True,  # 输出为字符串格式（带单位）
        print_per_layer_stat=True,  # 打印每层详细统计
        verbose=True
    )

    print(f"FLOPs: {flops}")
    print(f"Params: {params}")