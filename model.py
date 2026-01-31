import torch
import torch.nn as nn
from loss import LossFunction
from fuse_block import TransformerBlock_1
from wConv import wConv2d


# # #
class DepthAwareGatedResidualBlock(nn.Module):
    def __init__(self, channels):
        super(DepthAwareGatedResidualBlock, self).__init__()

        # 🎯 增加通道数处理小通道情况
        depth_mid_channels = max(4, channels // 4)  # 至少4个通道处理深度信息
        depth_out_channels = max(4, channels // 2)

        # 更强的深度特征提取
        self.depth_conv = nn.Sequential(
            nn.Conv2d(1, depth_mid_channels, kernel_size=3, padding=1),
            nn.BatchNorm2d(depth_mid_channels),
            nn.Mish(),
            nn.Conv2d(depth_mid_channels, depth_out_channels, kernel_size=3, padding=1),
            nn.BatchNorm2d(depth_out_channels),
            nn.Mish()
        )

        # 调整输入通道数
        self.conv1 = nn.Conv2d(channels + depth_out_channels, channels, kernel_size=3, padding=1)
        self.bn1 = nn.BatchNorm2d(channels)
        self.act = nn.Mish()
        self.conv2 = nn.Conv2d(channels, channels, kernel_size=3, padding=1)
        self.bn2 = nn.BatchNorm2d(channels)

        # 保留门控机制，但改进深度门控
        self.depth_gate = nn.Sequential(
            nn.Conv2d(1, max(4, channels // 4), kernel_size=3, padding=1),
            nn.Mish(),
            nn.Conv2d(max(4, channels // 4), channels, kernel_size=1),
            nn.Sigmoid()
        )

        self.feature_gate = nn.Sequential(
            nn.Conv2d(channels, channels, kernel_size=1),
            nn.Sigmoid()
        )

    def forward(self, x, depth):
        residual = x

        # 处理深度图
        if depth.size(1) == 3:
            depth_single = depth.mean(dim=1, keepdim=True)
        else:
            depth_single = depth

        if depth_single.shape[2:] != x.shape[2:]:
            depth_single = F.interpolate(depth_single, size=x.shape[2:],
                                         mode='bilinear', align_corners=False)

        # 提取深度特征
        depth_features = self.depth_conv(depth_single)

        # 将深度特征与原始特征拼接
        x_with_depth = torch.cat([x, depth_features], dim=1)

        # 特征变换（现在包含深度信息）
        x = self.conv1(x_with_depth)
        x = self.bn1(x)
        x = self.act(x)
        x = self.conv2(x)
        x = self.bn2(x)

        # 改进的门控机制
        depth_gate = self.depth_gate(depth_single)
        feature_gate = self.feature_gate(x)

        # 自适应权重融合，而不是简单平均
        gate_weights = torch.softmax(torch.stack([depth_gate.mean(), feature_gate.mean()]), dim=0)
        combined_gate = gate_weights[0] * depth_gate + gate_weights[1] * feature_gate

        # 残差连接
        x = combined_gate * x + (1 - combined_gate) * residual
        return x

#
# # # 单线
# class GatedResidualBlock(nn.Module):
#     def __init__(self, channels, ):
#         """
#         Args:
#             channels: 输入输出通道数
#             den_value: 密度函数值，默认为0.9（论文推荐的起始值）
#         """
#         super(GatedResidualBlock, self).__init__()
#
#         self.conv1 = nn.Conv2d(channels, channels, kernel_size=3, stride=1, padding=1)
#         self.bn1 = nn.BatchNorm2d(channels)
#         self.act = nn.Mish()
#
#         self.conv2 = nn.Conv2d(channels, channels, kernel_size=3, stride=1, padding=1)
#         self.bn2 = nn.BatchNorm2d(channels)
#         self.gate = nn.Sequential(
#             nn.Conv2d(channels, channels, kernel_size=1),
#             nn.Sigmoid()
#         )
#
#     def forward(self, x):
#         residual = x
#         x = self.conv1(x)
#         x = self.bn1(x)
#         x = self.act(x)
#         x = self.conv2(x)
#         x = self.bn2(x)
#         gate = self.gate(x)
#         x = gate * x + (1 - gate) * residual  # Sigmoid门控的残差连接
#         return x


import cv2
import numpy as np


class SimpleCannyEdgeDetector(nn.Module):
    def __init__(self, low_threshold=10, high_threshold=100):
        super(SimpleCannyEdgeDetector, self).__init__()
        self.low_threshold = low_threshold
        self.high_threshold = high_threshold

    def forward(self, depth, rgb):
        """
        depth: [B, 1, H, W] 或 [B, 3, H, W]
        rgb: [B, 3, H, W]
        return: 拼接后的特征, 边缘掩码, 单通道深度图
        """
        # 1. 深度图转换为单通道
        if depth.size(1) == 3:
            depth_single = depth.mean(dim=1, keepdim=True)
        else:
            depth_single = depth

        batch_size = depth_single.size(0)
        edge_masks = []

        # 2. 对每个样本单独处理
        for i in range(batch_size):
            # 转换为numpy数组
            depth_np = depth_single[i, 0].cpu().detach().numpy()

            # 归一化到0-255
            depth_np = (depth_np - depth_np.min()) / (depth_np.max() - depth_np.min() + 1e-6) * 255
            depth_np = depth_np.astype(np.uint8)

            # 应用Canny边缘检测
            edges = cv2.Canny(depth_np, self.low_threshold, self.high_threshold)

            # 转换回tensor
            edges_tensor = torch.from_numpy(edges).float().unsqueeze(0).unsqueeze(0)
            edge_masks.append(edges_tensor)

        # 3. 拼接所有样本
        E = torch.cat(edge_masks, dim=0).to(depth.device)
        E = E / 255.0  # 归一化到0-1

        # 4. 拼接边缘信息到RGB图像
        out = torch.cat([rgb, E], dim=1)

        return out, E, depth_single



import torch.nn.functional as F





import torchvision.transforms.functional as TF


class EnhanceNetwork(nn.Module):
    def __init__(self, layers, channels, base_threshold=0.03, adaptive_scale=0.02, use_learnable=True):
        super(EnhanceNetwork, self).__init__()

        # # 设置默认密度配置（全部使用列表）
        # if den_config is None:
        #     den_config = {
        #           'in_conv': [0.9],  # 输入卷积
        #         'main_conv': [0.9],  # 主要卷积层
        #         'residual': [0.9],  # 残差块
        #         'out_conv': [0.9]  # 输出卷积
        #     }

        kernel_size = 3
        dilation = 1
        padding = int((kernel_size - 1) / 2) * dilation

        self.in_conv = nn.Sequential(
            nn.Conv2d(in_channels=3, out_channels=channels, kernel_size=kernel_size, stride=1, padding=padding),
            nn.Mish()
        )

        # 单独处理边缘信息
        self.edge_conv = nn.Sequential(
            nn.Conv2d(in_channels=1, out_channels=channels, kernel_size=1),
            nn.Mish()
        )

        self.fusion = TransformerBlock_1(channels, channels, channels, num_heads=3)

        self.conv = nn.Sequential(
            nn.Conv2d(in_channels=channels, out_channels=channels, kernel_size=kernel_size, stride=1, padding=padding),
            nn.BatchNorm2d(channels),
            nn.Mish()
        )

        self.blocks = nn.ModuleList()
        for i in range(layers):
            self.blocks.append(self.conv)

        self.out_conv = nn.Sequential(
            nn.Conv2d(in_channels=channels, out_channels=3, kernel_size=3, stride=1, padding=1),
            nn.Sigmoid()
        )
        self.block = DepthAwareGatedResidualBlock(channels)

        # 🆕 修复：添加深度图处理相关属性
        self.depth_prepared = False
        self.depth_for_blocks = None

        # 使用Canny边缘检测
        self.dba = SimpleCannyEdgeDetector(low_threshold=10, high_threshold=100)
        # # 🆕 添加可视化相关变量
        # self.debug_visualize = True
        # self.debug_save_dir = "debug_edges"
        # self.debug_counter = 0

        # # 🆕 打印保存路径
        # import os
        # current_dir = os.getcwd()
        # debug_full_path = os.path.join(current_dir, self.debug_save_dir)
        # print(f"📁 边缘图片将保存到: {debug_full_path}")

    def forward(self, input, depth):
        fea = self.in_conv(input)

        # 重置深度图准备状态
        self.depth_prepared = False


        depth_input, edge_mask, depth_single = self.dba(depth, input)

        # 准备深度图供残差块使用
        if not self.depth_prepared:
            # 确保深度图为单通道
            if depth.size(1) == 3:
                depth_single_for_blocks = depth.mean(dim=1, keepdim=True)
            else:
                depth_single_for_blocks = depth

            # 调整尺寸到特征图大小
            target_size = (fea.shape[2], fea.shape[3])
            self.depth_for_blocks = F.interpolate(depth_single_for_blocks, size=target_size,
                                                  mode='bilinear', align_corners=False)
            self.depth_prepared = True


        # # 🆕 在这里添加可视化调用
        # if self.debug_visualize and self.debug_counter < 5:
        #     print(f"🔍 第 {self.debug_counter} 次调用可视化")
        #     self.visualize_edges(input, depth, edge_mask, depth_single)
        #     self.debug_counter += 1


        # 分别处理RGB和Edge
        rgb_fea = self.in_conv(input)  # 原始RGB特征
        edge_fea = self.edge_conv(edge_mask)  # 边缘特征
        # 融合两种特征
        combined_fea = rgb_fea + edge_fea

        fea = fea + self.fusion(combined_fea, depth)

        # 对cat的结果进行初步特征提取
        # depth_fea = self.in_conv(depth_input)

        # fea = fea + self.fusion(fea, depth)
        # fea = fea + self.fusion(depth_fea, depth)

        for conv in self.blocks:
            fea = fea + conv(fea)

            # depth_fea=depth_fea+conv(depth_fea)

#            fea = self.block(fea)
            fea = self.block(fea, self.depth_for_blocks)

        # depth_fea=self.block(depth_fea)
            # catfea=torch.cat([fea,depth_fea],dim=1)---64
        # 1.作为残差项/直接cat
        # catfea=torch.cat([fea,depth_fea],dim=1)---64
        # catfea=fea+depth_fea---32
        #
        fea = self.out_conv(fea)
        # catfea=self.out_conv(catfea)
        illu = fea + input
        # illu=catfea+input
        illu = torch.clamp(illu, 0.0001, 1)

        return illu

    # def visualize_edges(self, input, depth, edge_mask, depth_single):
    #     import os
    #     import matplotlib
    #     matplotlib.use('Agg')
    #     import matplotlib.pyplot as plt
    #
    #     full_save_dir = os.path.join(os.getcwd(), self.debug_save_dir)
    #     os.makedirs(full_save_dir, exist_ok=True)
    #
    #     batch_size = input.size(0)
    #     print(f"📊 处理批次，样本数量: {batch_size}")
    #
    #     for i in range(min(batch_size, 2)):
    #         # 准备图像
    #         rgb_img = input[i].cpu().detach().numpy()
    #         rgb_img = np.transpose(rgb_img, (1, 2, 0))
    #         rgb_img = np.clip(rgb_img, 0, 1)
    #
    #         # 原始3通道深度图
    #         depth_original = depth[i].cpu().detach().numpy()
    #         if depth_original.shape[0] == 3:
    #             depth_original_rgb = np.transpose(depth_original, (1, 2, 0))
    #             depth_original_rgb = np.clip(depth_original_rgb, 0, 1)
    #         else:
    #             depth_original_rgb = np.stack([depth_original.squeeze()] * 3, axis=2)
    #             depth_original_rgb = np.clip(depth_original_rgb, 0, 1)
    #
    #         # 单通道深度图
    #         depth_single_img = depth_single[i].cpu().detach().numpy().squeeze()
    #         edge_img = edge_mask[i].cpu().detach().numpy().squeeze()
    #
    #         # 创建子图
    #         fig, axes = plt.subplots(2, 2, figsize=(12, 10))
    #
    #         # 显示RGB图像
    #         axes[0, 0].imshow(rgb_img)
    #         axes[0, 0].set_title('RGB Input')
    #         axes[0, 0].axis('off')
    #
    #         # 显示原始3通道深度图（彩色）
    #         axes[0, 1].imshow(depth_original_rgb)
    #         axes[0, 1].set_title('Original 3-Channel Depth Map')
    #         axes[0, 1].axis('off')
    #
    #         # 🎯 修正：单通道深度图显示为灰度
    #         axes[1, 0].imshow(depth_single_img, cmap='gray')
    #         axes[1, 0].set_title('Single Channel Depth (Grayscale)')
    #         axes[1, 0].axis('off')
    #
    #         # 显示边缘检测结果
    #         axes[1, 1].imshow(edge_img, cmap='gray')
    #         axes[1, 1].set_title(f'Canny Edges (count: {np.sum(edge_img):.0f})')
    #         axes[1, 1].axis('off')
    #
    #         # 保存图像
    #         save_path = os.path.join(full_save_dir, f'edge_visualization_{self.debug_counter}_{i}.png')
    #         plt.savefig(save_path, bbox_inches='tight', dpi=150)
    #         plt.close()
    #
    #         if os.path.exists(save_path):
    #             file_size = os.path.getsize(save_path)
    #             print(f"✅ 保存成功: {save_path} (大小: {file_size} 字节)")


class ChannelAwareLUT(nn.Module):
    """基于论文的通道感知查找表"""

    def __init__(self, lut_size=33):
        super(ChannelAwareLUT, self).__init__()
        self.lut_size = lut_size

        # 初始化LUT：N×3的可学习参数
        # 论文提到要特别处理绿色通道过度强调的问题
        initial_lut = torch.ones(lut_size, 3)

        # 对绿色通道进行初始抑制（解决论文中提到的过度绿色问题）
        # 绿色通道初始值稍微降低
        initial_lut[:, 1] = torch.linspace(0.8, 1.0, lut_size)

        self.lut = nn.Parameter(initial_lut)

    def forward(self, x):
        """
        x: 输入图像 [B, 3, H, W]，值范围[0,1]
        返回: 色彩校正后的图像 [B, 3, H, W]
        """
        B, C, H, W = x.shape

        # 确保输入在[0,1]范围内
        x = torch.clamp(x, 0, 1)

        # 重塑为 [B*H*W, 3]
        x_flat = x.permute(0, 2, 3, 1).reshape(-1, 3)

        # 计算LUT索引 [0, lut_size-1]
        indices = (x_flat * (self.lut_size - 1)).long()
        indices = torch.clamp(indices, 0, self.lut_size - 1)

        # 从LUT中检索颜色值
        corrected = torch.zeros_like(x_flat)
        for c in range(3):  # 分别处理每个通道
            corrected[:, c] = self.lut[indices[:, c], c]

        # 重塑回原始维度
        corrected = corrected.reshape(B, H, W, 3).permute(0, 3, 1, 2)

        return torch.clamp(corrected, 0, 1)


class HybridColorCorrection(nn.Module):
    """混合色彩校正方法：结合矩阵校正"""

    def __init__(self):
        super(HybridColorCorrection, self).__init__()


        self.color_matrix = nn.Parameter(torch.eye(3))


        self.green_adjust = nn.Parameter(torch.tensor(0.95))

        # 可学习的偏置
        self.bias = nn.Parameter(torch.zeros(3))

    def forward(self, x):
        B, C, H, W = x.shape

        # 应用色彩校正矩阵
        x_reshaped = x.permute(0, 2, 3, 1).reshape(-1, 3)
        corrected = x_reshaped @ self.color_matrix.T + self.bias


        green_channel = corrected[:, 1:2] * self.green_adjust
        corrected = torch.cat([corrected[:, 0:1], green_channel, corrected[:, 2:3]], dim=1)

        corrected = corrected.reshape(B, H, W, 3).permute(0, 3, 1, 2)
        return torch.clamp(corrected, 0, 1)


class ColorCorrectionModule(nn.Module):
    """修复后的色彩校正模块"""

    def __init__(self, method='hybrid'):
        """
        method: 'hybrid' - 混合方法（推荐）, 'lut' - 纯LUT方法
        """
        super(ColorCorrectionModule, self).__init__()
        self.method = method

        if method == 'hybrid':
            self.correction = HybridColorCorrection()
        elif method == 'lut':
            self.correction = ChannelAwareLUT()
        else:
            raise ValueError("方法必须是 'hybrid' 或 'lut'")

        # 调试计数器
        self.debug_counter = 0

    def forward(self, input):
        # 调试信息
        if self.debug_counter < 3:
            print(f"🎨 色彩校正模块工作状态:")
            if hasattr(self.correction, 'color_matrix'):
                print(f"   色彩矩阵:\n{self.correction.color_matrix}")
            if hasattr(self.correction, 'green_adjust'):
                print(f"   绿色调整因子: {self.correction.green_adjust.item():.3f}")
            if hasattr(self.correction, 'lut'):
                print(f"   LUT大小: {self.correction.lut.shape}")
                print(f"   绿色通道LUT范围: [{self.correction.lut[:, 1].min().item():.3f}, "
                      f"{self.correction.lut[:, 1].max().item():.3f}]")

            print(f"   输入范围: [{input.min().item():.3f}, {input.max().item():.3f}]")
            self.debug_counter += 1

        corrected = self.correction(input)

        # 调试输出范围
        if self.debug_counter <= 3:
            print(f"   输出范围: [{corrected.min().item():.3f}, {corrected.max().item():.3f}]")
            print(f"   变化量: {(corrected - input).abs().mean().item():.6f}")
            print("-" * 50)

        return corrected


class Network_woCalibrate(nn.Module):
    def __init__(self, color_correction_method='hybrid'):
        super().__init__()
        self.enhance = EnhanceNetwork(layers=2, channels=3, base_threshold=0.03,
                                      adaptive_scale=0.02, use_learnable=True)

        # 使用修复后的色彩校正模块
        self.color_correction = ColorCorrectionModule(method=color_correction_method)
        self._criterion = LossFunction()

    def weights_init(self, m):
        if isinstance(m, nn.Conv2d):
            m.weight.data.normal_(0, 0.02)
            m.bias.data.zero_()
        elif isinstance(m, nn.BatchNorm2d):
            m.weight.data.normal_(1., 0.02)
        elif isinstance(m, ColorCorrectionModule):
            # 特别初始化色彩校正模块
            if hasattr(m.correction, 'green_adjust'):
                # 初始化绿色抑制因子
                m.correction.green_adjust.data = torch.tensor(0.95)
                print("🎨 初始化绿色通道抑制因子: 0.95")
            if hasattr(m.correction, 'color_matrix'):
                # 确保色彩矩阵初始合理
                with torch.no_grad():
                    m.correction.color_matrix.data = torch.eye(3)
                print("🎨 初始化色彩校正矩阵为单位矩阵")
            if hasattr(m.correction, 'lut'):
                # 初始化LUT，特别处理绿色通道
                with torch.no_grad():
                    m.correction.lut.data[:, 1] = torch.linspace(0.8, 1.0, m.correction.lut_size)
                print("🎨 初始化LUT，绿色通道范围[0.8, 1.0]")

    def forward(self, input, depth):
        i = self.enhance(input, depth)
        r = input / i
        r = torch.clamp(r, 0, 1)

        # 应用颜色校正
        corrected_r = self.color_correction(r)

        return i, corrected_r, depth

    def _loss(self, input, depth):
        i, r, d = self(input, depth)
        loss_semantic = self._criterion(input, i)
        loss_depth = self._criterion(input, d)
        loss = loss_semantic + loss_depth
        return loss

def count_parameters(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)

net = Network_woCalibrate()
total_params = count_parameters(net)
print(f"Total trainable parameters: {total_params}")

import torch
from thop import profile

input_tensor = torch.randn(1, 3, 480, 600)  # Replace height and width with your input size
model = Network_woCalibrate()
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
# Move the model and input tensor to the same device (e.g., CPU or GPU)
model.to(device)
input_tensor = input_tensor.to(device)

flops, params = profile(model, inputs=(input_tensor,input_tensor))
print(f"FLOPs: {flops / 1e9} G FLOPs")  # Convert FLOPs to Giga FLOPs



