import torch
import torch.nn.functional as F

from e2cnn import gspaces
from e2cnn import nn

from .kernels import gaussian_multiple_channels
import math

class GatedFusion(torch.nn.Module):
    def __init__(self, in_channels):
        super(GatedFusion, self).__init__()
        self.gate_conv = torch.nn.Sequential(
            torch.nn.Conv2d(in_channels, 1, kernel_size=3, padding=1),
            torch.nn.Sigmoid()
        )

    def forward(self, cat_input):
        gate = self.gate_conv(cat_input)
        orig = cat_input[:, 0:1, :, :]
        keypoint = cat_input[:, 1:2, :, :]
        fused = gate * keypoint + (1 - gate) * orig
        return fused

class DirectionAttentionFusion(torch.nn.Module):
    def __init__(self, num_directions, channels, reduction=4):
        super(DirectionAttentionFusion, self).__init__()
        self.num_directions = num_directions
        self.channels = channels
        self.fc = torch.nn.Sequential(
            torch.nn.Linear(num_directions, num_directions // reduction, bias=True),
            torch.nn.ReLU(inplace=True),
            torch.nn.Linear(num_directions // reduction, num_directions, bias=True)
        )
        self.softmax = torch.nn.Softmax(dim=1)

    def forward(self, x):
        B, D, C, H, W = x.shape
        x_pool = x.view(B, D, -1).mean(dim=2)  # shape: [B, D]
        weights = self.fc(x_pool)              # shape: [B, D]
        weights = self.softmax(weights).view(B, D, 1, 1, 1)  # shape: [B, D, 1, 1, 1]
        x_weighted = x * weights  # shape: [B, D, C, H, W]
        # shape: [B, C, H, W]
        fused = x_weighted.sum(dim=1)
        return fused

# def first_order_gaussian_multiple_channels(num_channels, sigma):
#     """
#      用于生成一个多方向的一阶高斯导数滤波器
#     :param num_channels:指定生成的滤波器的数量，每个滤波器对应一个不同的方向
#     :param sigma:高斯分布的标准差
#     :return:返回包含多个方向的一阶高斯导数滤波器的权重张量
#     """
#     wid = 5  # 高斯核的半径（或宽度）
#     p = num_channels  # 要生成的滤波器的数量，p 表示高斯导数滤波器的方向数量
#     size = 2 * wid + 1  # 计算得到高斯核的尺寸
#     x = torch.arange(-wid, wid + 1, 1, dtype=torch.float)  # 从 -wid 到 wid 的范围内的值，表示水平坐标
#     y = x.unsqueeze(1)  # 通过 unsqueeze 扩展为二维张量，以便与 x 对齐，表示垂直坐标
#     # 初始化一个形状为 (p, 1, size, size) 的零张量，p 为通道数，1表示只有一个通道(通道数),这里指的是每个方向只有一个高斯核，size 为高斯核的尺寸
#     weights = torch.zeros((p, 1, size, size), dtype=torch.float32)
#     for direction in range(0, p):  # 遍历十六个方向
#         theta = torch.tensor(direction * 2 * np.pi / p, dtype=torch.float32)  # 每次循环计算一个方向的角度 theta
#         # 计算高斯核：使用标准高斯公式，结合 x 和 y 坐标以及标准差 sigma
#         gaussian = torch.exp(-1 * ((x ** 2 + y ** 2) / (2 * (sigma.cpu() ** 2)))) / (2 * math.pi * (sigma.cpu() ** 2))
#         # 计算了一阶高斯导数滤波器在指定方向𝜃上的值,x * torch.cos(theta) + y * torch.sin(theta) 计算了在方向𝜃上，点 (x, y) 相对于中心 (0, 0) 的投影
#         first_order_part = - 1 / (sigma.cpu() ** 2) * (x * torch.cos(theta) + y * torch.sin(theta))
#         first_order_gaussin = first_order_part * gaussian  # 生成了一个一阶高斯导数滤波器，其可以在指定方向 theta 上检测图像的变化
#         first_order_gaussin = first_order_gaussin.to(dtype=torch.float32)
#         # 以下中的0代表:对于每个方向，选择第一个通道
#         weights[direction, 0, :, :] = first_order_gaussin  # 计算得到的高斯导数核存入权重张量的对应位置
#
#     return weights
#
#
# def second_order_gaussian_multiple_channels(num_channels, sigma):
#     """
#     该函数用于计算多个方向上的二阶高斯导数滤波器，并将结果存储在一个四维张量中
#     :param num_channels: 表示滤波器的方向数，即需要计算的滤波器的数量
#     :param sigma:高斯核的标准差
#     :return:
#     """
#     wid = 5  # 滤波器的半径
#     p = num_channels  # 要计算的方向数
#     size = 2 * wid + 1  # 计算高斯核的尺寸
#     x = torch.arange(-wid, wid + 1, 1, dtype=torch.float)  # 生成从 -wid 到 wid 的一维张量。这里是滤波器的水平坐标轴
#     y = x.unsqueeze(1)  # 表示滤波器的垂直坐标轴
#     weights = torch.zeros((p, 1, size, size),  # 1表示只有一个通道(通道数)
#                           dtype=torch.float32)  # 初始化一个形状为 (p, 1, size, size) 的四维张量，表示 p 个方向，每个方向有一个 size x size 的滤波器
#     for direction in range(0, p):  # 遍历每一个方向
#         theta = torch.tensor(direction * 2 * np.pi / p, dtype=torch.float32)  # 计算当前方向的角度
#         gaussian = torch.exp(-1 * ((x ** 2 + y ** 2) / (2 * (sigma.cpu() ** 2)))) / (
#                 2 * math.pi * (sigma.cpu() ** 2))  # 计算标准高斯核的值
#         # 计算方向 θ上的 二阶高斯导数的值
#         second_order_part = 1 / (sigma.cpu() ** 2) * (
#                 1 / (sigma.cpu() ** 2) * ((x * torch.cos(theta) + y * torch.sin(theta)) ** 2) - 1)
#         second_order_gaussin = second_order_part * gaussian  # 计算最终的二阶高斯导数滤波器
#         second_order_gaussin = second_order_gaussin.to(dtype=torch.float32)
#         # 将计算得到的二阶高斯导数滤波器 second_order_gaussin 存储到 weights 张量中的 direction 方向的 0 通道中
#         weights[direction, 0, :, :] = second_order_gaussin
#
#     return weights

def first_order_gaussian_multiple_channels(num_channels, sigma):
    wid = 5
    if torch.is_tensor(sigma):
        device, dtype = sigma.device, sigma.dtype
    else:
        device, dtype = torch.device('cpu'), torch.float32
        sigma = torch.tensor(sigma, device=device, dtype=dtype)

    p = num_channels
    k = 2 * wid + 1

    x = torch.arange(-wid, wid + 1, device=device, dtype=dtype)          # [k]
    y = x.unsqueeze(1)                                                    # [k,1]
    r2 = x**2 + y**2                                                      # [k,k]

    inv_sigma2 = 1.0 / (sigma**2)                                         # scalar tensor
    gaussian = torch.exp(-0.5 * r2 * inv_sigma2) / (2 * math.pi * sigma**2)  # [k,k]

    theta = torch.arange(p, device=device, dtype=dtype) * (2 * math.pi / p)   # [p]
    cos_t = torch.cos(theta).view(p, 1, 1)                                    # [p,1,1]
    sin_t = torch.sin(theta).view(p, 1, 1)                                    # [p,1,1]

    x_row = x.view(1, 1, k)                                                   # [1,1,k]
    y_col = y.view(1, k, 1)                                                   # [1,k,1]
    proj = x_row * cos_t + y_col * sin_t                                      # [p,k,k]

    kernels = -(proj * inv_sigma2) * gaussian.unsqueeze(0)                    # [p,k,k]

    return kernels.unsqueeze(1)
def second_order_gaussian_multiple_channels(num_channels, sigma):
    wid = 5
    if torch.is_tensor(sigma):
        device, dtype = sigma.device, sigma.dtype
    else:
        device, dtype = torch.device('cpu'), torch.float32
        sigma = torch.tensor(sigma, device=device, dtype=dtype)

    p = num_channels
    k = 2 * wid + 1

    x = torch.arange(-wid, wid + 1, device=device, dtype=dtype)          # [k]
    y = x.unsqueeze(1)                                                    # [k,1]
    r2 = x**2 + y**2                                                      # [k,k]

    inv_sigma2 = 1.0 / (sigma**2)
    gaussian = torch.exp(-0.5 * r2 * inv_sigma2) / (2 * math.pi * sigma**2)   # [k,k]

    theta = torch.arange(p, device=device, dtype=dtype) * (2 * math.pi / p)   # [p]
    cos_t = torch.cos(theta).view(p, 1, 1)                                    # [p,1,1]
    sin_t = torch.sin(theta).view(p, 1, 1)                                    # [p,1,1]

    x_row = x.view(1, 1, k)                                                   # [1,1,k]
    y_col = y.view(1, k, 1)                                                   # [1,k,1]
    proj = x_row * cos_t + y_col * sin_t                                      # [p,k,k]

    second_part = inv_sigma2 * (inv_sigma2 * (proj**2) - 1.0)                 # [p,k,k]
    kernels = second_part * gaussian.unsqueeze(0)                              # [p,k,k]

    return kernels.unsqueeze(1)



class KeypointDetector(torch.nn.Module):
    def __init__(self, num_channels=16, sigma=1.3):
        super(KeypointDetector, self).__init__()
        self.num_channels = num_channels
        self.sigma1 = torch.nn.Parameter(torch.tensor([1.3], dtype=torch.float32))  # 可训练 sigma

    def compute_handcrafted_features_third(self, input_data_resized):
        self.sigma1.data = self.sigma1.data.clamp(min=0.5, max=10)
        device = input_data_resized.device
        kernel_first = first_order_gaussian_multiple_channels(self.num_channels, self.sigma1)
        kernel_first = kernel_first.to(device)
        kernel_second = second_order_gaussian_multiple_channels(self.num_channels, self.sigma1)
        kernel_second = kernel_second.to(device)
        features_t_first = F.conv2d(input_data_resized, kernel_first, groups=1, padding=[5, 5])
        features_t_second = F.conv2d(input_data_resized, kernel_second, groups=1,
                                     padding=[5, 5])
        features_t = torch.abs(features_t_first * features_t_second)
        return features_t

    def forward(self, x):
        assert self.num_channels > 0, "You need to specify a valid number of channels"

        results = []
        for i in range(8):
            single_channel_tensor = self.compute_handcrafted_features_third(x)[:, i:i + 1, :, :]
            results.append(single_channel_tensor)

        output = torch.cat(results, dim=1)

        return output


class DKD_Net(torch.nn.Module):
    def __init__(self, args, device):
        super(DKD_Net, self).__init__()

        self.pyramid_levels = 3
        self.factor_scaling = args.factor_scaling_pyramid

        self.keypoint_detector = KeypointDetector(num_channels=16, sigma=1.3)

        # Smooth Gausian Filter
        num_channels = 1
        self.gaussian_avg = gaussian_multiple_channels(num_channels, 1.5)

        r2_act = gspaces.Rot2dOnR2(N=args.group_size)
        self.feat_type_in = nn.FieldType(r2_act,
                                         num_channels * [r2_act.trivial_repr])  ## input 1 channels (gray scale image)

        feat_type_out1 = nn.FieldType(r2_act, args.dim_first * [r2_act.regular_repr])
        feat_type_out2 = nn.FieldType(r2_act, args.dim_second * [r2_act.regular_repr])
        feat_type_out3 = nn.FieldType(r2_act, args.dim_third * [r2_act.regular_repr])

        feat_type_ori_est = nn.FieldType(r2_act, [r2_act.regular_repr])

        self.block1 = nn.SequentialModule(
            nn.R2Conv(self.feat_type_in, feat_type_out1, kernel_size=5, padding=2, bias=False),
            nn.InnerBatchNorm(feat_type_out1),
            nn.ReLU(feat_type_out1, inplace=True)
        )
        self.block2 = nn.SequentialModule(
            nn.R2Conv(feat_type_out1, feat_type_out2, kernel_size=5, padding=2, bias=False),
            nn.InnerBatchNorm(feat_type_out2),
            nn.ReLU(feat_type_out2, inplace=True)
        )
        self.block3 = nn.SequentialModule(
            nn.R2Conv(feat_type_out2, feat_type_out3, kernel_size=5, padding=2, bias=False),
            nn.InnerBatchNorm(feat_type_out3),
            nn.ReLU(feat_type_out3, inplace=True)
        )

        self.ori_learner = nn.SequentialModule(
            nn.R2Conv(feat_type_out3, feat_type_ori_est, kernel_size=1, padding=0, bias=False)
            ## Channel pooling by 8*G -> 1*G conv.
        )
        self.softmax = torch.nn.Softmax(dim=1)

        self.gpool = nn.GroupPooling(feat_type_out3)
        self.last_layer_learner = torch.nn.Sequential(
            torch.nn.BatchNorm2d(num_features=args.dim_third * self.pyramid_levels),
            torch.nn.Conv2d(in_channels=args.dim_third * self.pyramid_levels, out_channels=1, kernel_size=1, bias=True),
            torch.nn.ReLU(inplace=True)  ## clamp to make the scores positive values.
        )

        self.dim_third = args.dim_third
        self.group_size = args.group_size
        self.exported = False

        self.dir_fusion_score = DirectionAttentionFusion(num_directions=8, channels=1, reduction=4)
        self.dir_fusion_ori = DirectionAttentionFusion(num_directions=8, channels=self.group_size, reduction=4)
        self.gated_fusion = GatedFusion(in_channels=2)

    def export(self):
        for name, module in dict(self.named_modules()).copy().items():
            if isinstance(module, nn.EquivariantModule):
                # print(name, "--->", module)
                module = module.export()  # 导出
                setattr(self, name, module)
        self.exported = True

    def forward(self, input_data):
        # 输入: [B,1,192,192]
        keypoints_map = self.keypoint_detector(input_data)  # 输出: [B,8,192,192]
        keypoints_score_maps = []
        keypoints_ori_maps = []
        for i in range(keypoints_map.shape[1]):  # 遍历 8 个方向
            keypoint_channel = keypoints_map[:, i:i + 1, :, :]  # [B,1,H,W]
            cat_input = torch.cat([input_data, keypoint_channel], dim=1)  # [B,2,H,W]
            fused_input = self.gated_fusion(cat_input)

            features_key, features_ori = self.compute_features(fused_input)
            # features_key: [B,1,H,W]；features_ori: [B,dim_third,H,W]
            keypoints_score_maps.append(features_key)
            keypoints_ori_maps.append(features_ori)

        score_stack = torch.stack(keypoints_score_maps, dim=1)  # [B,8,1,H,W]
        ori_stack = torch.stack(keypoints_ori_maps, dim=1)  # [B,8,36,H,W]
        fused_score_map = self.dir_fusion_score(score_stack)  # [B,1,H,W]
        fused_ori_map = self.dir_fusion_ori(ori_stack)  # [B,36,H,W]
        return fused_score_map, fused_ori_map

    def compute_features(self, input_data):

        B, _, H, W = input_data.shape

        for idx_level in range(self.pyramid_levels):
            with torch.no_grad():
                input_data_resized = self._resize_input_image(input_data, idx_level, H, W)

            if H > 2500 or W > 2500:
                features_t, features_o = self._forwarding_networks_divide_grid(input_data_resized)
            else:
                features_t, features_o = self._forwarding_networks(input_data_resized)

            features_t = F.interpolate(features_t, size=(H, W), align_keypoints=True, mode='bilinear')
            features_o = F.interpolate(features_o, size=(H, W), align_keypoints=True, mode='bilinear')

            if idx_level == 0:
                features_key = features_t
                features_ori = features_o
            else:
                features_key = torch.cat([features_key, features_t], axis=1)
                features_ori = torch.add(features_ori, features_o)

        features_key = self.last_layer_learner(features_key)
        features_ori = self.softmax(features_ori)

        return features_key, features_ori

    def _forwarding_networks(self, input_data_resized):
        features_t = nn.GeometricTensor(input_data_resized, self.feat_type_in) \
            if not self.exported else input_data_resized

        features_t = self.block1(features_t)
        features_t = self.block2(features_t)
        features_t = self.block3(features_t)

        features_o = self.ori_learner(features_t)  ## self.cpool
        features_o = features_o.tensor if not self.exported else features_o

        features_t = self.gpool(features_t)
        features_t = features_t.tensor if not self.exported else features_t

        return features_t, features_o

    def _forwarding_networks_divide_grid(self, input_data_resized):
        ## for inference time high resolution image. # spatial grid 4
        B, _, H_resized, W_resized = input_data_resized.shape
        features_t = torch.zeros(B, self.dim_third, H_resized, W_resized).cuda()
        features_o = torch.zeros(B, self.group_size, H_resized, W_resized).cuda()
        h_divide = 2
        w_divide = 2
        for idx in range(h_divide):
            for jdx in range(w_divide):
                h_start = H_resized // h_divide * idx
                w_start = W_resized // w_divide * jdx
                h_end = H_resized // h_divide * (idx + 1)
                w_end = W_resized // w_divide * (jdx + 1)
                input_data_divided = input_data_resized[:, :, h_start:h_end, w_start:w_end]
                features_t_temp, features_o_temp = self._forwarding_networks(input_data_divided)
                ## take into the values.
                features_t[:, :, h_start:h_end, w_start:w_end] = features_t_temp
                features_o[:, :, h_start:h_end, w_start:w_end] = features_o_temp

        return features_t, features_o

    def _resize_input_image(self, input_data, idx_level, H, W):
        if idx_level == 0:
            input_data_smooth = input_data
        else:
            input_data_smooth = F.conv2d(input_data, self.gaussian_avg.to(input_data.device), padding=[3, 3])

        target_resize = int(H / (self.factor_scaling ** idx_level)), int(W / (self.factor_scaling ** idx_level))

        input_data_resized = F.interpolate(input_data_smooth, size=target_resize, align_keypoints=True, mode='bilinear')

        input_data_resized = self.local_norm_image(input_data_resized)

        return input_data_resized

    # def _resize_input_image(self, input_data, idx_level, H, W):
    #     if idx_level == 0:
    #         input_data_smooth = input_data
    #     else:
    #         num_ch = input_data.shape[1]  # 比如 15
    #         gaussian_kernel = self.gaussian_avg.to(input_data.device)
    #         gaussian_kernel = gaussian_kernel.expand(num_ch, -1, -1, -1)  # 扩展为 [num_ch, 1, 7, 7]
    #         input_data_smooth = F.conv2d(input_data, gaussian_kernel, padding=3, groups=num_ch)
    #     target_resize = int(H / (self.factor_scaling ** idx_level)), int(W / (self.factor_scaling ** idx_level))
    #     input_data_resized = F.interpolate(input_data_smooth, size=target_resize, align_keypoints=True, mode='bilinear')
    #     input_data_resized = self.local_norm_image(input_data_resized)
    #     return input_data_resized

    def local_norm_image(self, x, k_size=65, eps=1e-10):
        pad = int(k_size / 2)

        x_pad = F.pad(x, (pad, pad, pad, pad), mode='reflect')
        x_mean = F.avg_pool2d(x_pad, kernel_size=[k_size, k_size], stride=[1, 1], padding=0)  ## padding='valid'==0
        x2_mean = F.avg_pool2d(torch.pow(x_pad, 2.0), kernel_size=[k_size, k_size], stride=[1, 1], padding=0)

        x_std = (torch.sqrt(torch.abs(x2_mean - x_mean * x_mean)) + eps)
        x_norm = (x - x_mean) / (1. + x_std)

        return x_norm


def count_model_parameters(model):
    ## Count the number of learnable parameters.
    print("================ List of Learnable model parameters ================ ")
    for n, p in model.named_parameters():
        if p.requires_grad:
            print("{} {}".format(n, p.data.shape))
        else:
            print("\n\n\n None learnable params {} {}".format(n, p.data.shape))
    model_parameters = filter(lambda p: p.requires_grad, model.parameters())
    params = sum([torch.prod(torch.tensor(p.size())) for p in model_parameters])
    print("The number of learnable parameters : {} ".format(params.data))
    print("==================================================================== ")
