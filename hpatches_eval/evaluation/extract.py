## This is merged files extract_multiscale_features.py and evaluation.py
import os, cv2, torch, tqdm
import numpy as np
import torch.nn.functional as F
from skimage.transform import pyramid_gaussian



from training.model.load_models import load_detector,load_descriptor
from utils.orientation_tools import obtain_orientation_value_map
import utils.geometry_tools as geo_tools
import utils.desc_aux_function as desc_aux
from evaluation.evaluation_tools import *


class MultiScaleFeatureExtractor:

    def __init__(self, args, exp_name, split, dataset_dir='datasets'):

        ## configurations
        self.num_points = args.num_points  # 从配置参数中读取需要提取的特征点总数，并赋值给实例变量 self.num_points
        self.pyramid_levels = args.pyramid_levels  # 从 args 中读取金字塔的层数，用于后续构造多尺度金字塔
        self.upsampled_levels = args.upsampled_levels  # 从 args 中读取上采样层数，即对原始图像进行上采样的次数。

        self.border_size = args.border_size  # 设置特征提取时需要排除的边界大小，防止边缘区域产生错误特征
        self.nms_size = args.nms_size  # 设定 NMS 的窗口大小，用于筛选局部极值点
        self.desc_scale_factor = 2.0  # 将描述子提取时的缩放因子固定为 2.0
        self.scale_factor_levels = np.sqrt(2)  # 定义图像金字塔层与层之间的缩放比例，这里设为 √2

        # 调用 load_hpatches_images 函数加载 HPatches 数据集中对应 split 的图像列表，并存入 self.image_list
        #self.image_list, _ = load_hpatches_images(dataset_dir, split)

        self.save_feat_dir = make_save_dir(exp_name)  # 根据实验名称创建一个用于保存提取特征的目录，方便后续存储结果

        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

        self.model1 = load_detector(args, device)  # 调用 load_detector 函数加载特征点检测模型，并将其存储在 self.model1 中
        self.model2 = load_descriptor(args, device)  # 加载描述子模型

        ## points level define (Image Pyramid level)
        point_level = []  # 初始化一个空列表，用于存储每一层级的特征点数量。
        tmp = 0.0  # 定义一个累加变量 tmp，用来计算归一化因子
        factor_points = (self.scale_factor_levels ** 2)  # 计算尺度因子的平方（√2 的平方等于 2），用于调整不同层级的点数比例
        self.levels = self.pyramid_levels + self.upsampled_levels + 1  # 总层数为金字塔层数加上上采样层数，再加上原始尺度层（+1）
        for idx_level in range(self.levels):  # 遍历各层级计算点数分配
            # 对每一层，根据与上采样层数的差值计算归一化因子并累加，目的是将总特征点数按照比例分配到每个层级
            tmp += factor_points ** (-1 * (idx_level - self.upsampled_levels))
            # 计算并保存当前层的特征点数
            point_level.append(self.num_points * factor_points ** (-1 * (idx_level - self.upsampled_levels)))

        # 归一化各层级的点数分配
        self.point_level = np.asarray(list(map(lambda x: int(x / tmp) + 1, point_level)))

        ## GPU
        self.device = device

        # 输出当前采用的描述子提取方法，方便调试和记录实验配置。
        print("Descriptor extraction method : ", args.descriptor)
        # 打印特征保存路径
        print('Extract features at : {}'.format(self.save_feat_dir))

    def extract_hpatches(self, model1=None):
        """
        定义 extract_hpatches 方法，负责遍历所有图像并进行特征提取，可选传入 model1 作为检测模型。
        :param model1:
        :return:
        """
        if self.model1 is not None and model1 is None:  ## if not use pre-defined model.
            # 如果没有传入其他模型，则使用类中预加载的 self.model1 作为特征检测模型
            model1 = self.model1

        # 禁用梯度计算
        with torch.no_grad():
            iterate = tqdm.tqdm(self.image_list, total=len(self.image_list))

            for path in iterate:
                # 提取单张图像的特征
                # 调用内部的 _extract_features 方法对当前图像进行特征提取，返回特征点坐标（im_pts）、对应的描述子（descriptors）和方向值（ori_values）
                im_pts, descriptors, ori_values = self._extract_features(path, model1)

                # 调用 _save_features 方法将提取的特征保存到预先定义的目录中
                self._save_features(path, im_pts, descriptors, ori_values)

                # 构造一个描述字符串，从路径中取最后两个部分（通常为目录和文件名），用于指示当前正在处理的图像
                msg = "Extract {}".format('/'.join(path.split('/')[-2:]))
                # 将生成的描述信息设置给 tqdm 进度条，实时显示当前处理状态
                iterate.set_description(msg)

    @staticmethod
    def read_image(path):
        """
        读取图像转化为灰度图像并进行归一化
        :param path:
        :return:
        """
        im = cv2.cvtColor(cv2.imread(path), cv2.COLOR_BGR2GRAY)[np.newaxis, :, :]  ## (1, H, W)
        im = im.astype(float) / im.max()
        return im

    def _extract_features(self, path, model1):
        """
        用于从给定图像路径提取特征。参数 model1 通常是预训练好的检测模型
        :param path:给定图像路径
        :param model1:预训练好的检测模型
        :return:返回关键点坐标（im_pts）、对应的描述子（descriptors）以及每个关键点的方向值（ori_values）
        """
        image = self.read_image(path)  # 调用上面定义的 read_image 函数，读取并预处理图像

        # 使用检测模型 model1 对图像进行前向传播，计算得到两个结果:多尺度响应图,包含方向信息的图
        score_maps, ori_maps = self._compute_score_maps(image, model1)

        # 根据计算得到的 score_maps，使用非极大值抑制（NMS）和其他策略提取关键点的坐标。最终得到一组关键点坐标（im_pts）
        im_pts = self._estimate_keypoint_coordinates(score_maps)

        # 使用前面得到的关键点坐标和方向图（ori_maps）进一步估计每个关键点的准确方向（ori_values）。
        im_pts, ori_values = self._estimate_orientations(im_pts, ori_maps)

        # 根据图像和经过方向校正的关键点，提取描述子。
        descriptors = self._extract_descriptors(image, im_pts)

        return im_pts, descriptors, ori_values

    def _compute_score_maps(self, image, model1):
        """
        用于计算图像在不同尺度下的特征响应图（score maps）和方向图（orientation maps）
        :param image:输入图像
        :param model1:特征检测模型
        :return:包含了各个尺度层下的特征检测分数和方向信息。
        """
        # 使用pyramid_gaussian 函数构建高斯金字塔，将原图像进行下采样
        pyramid = pyramid_gaussian(image, max_layer=self.pyramid_levels, downscale=self.scale_factor_levels)
        # 调用自定义的 upsample_pyramid 函数，对图像进行上采样，生成上采样金字塔
        up_pyramid = upsample_pyramid(image, upsampled_levels=self.upsampled_levels,
                                      scale_factor_levels=self.scale_factor_levels)

        score_maps = {}  # 用于存储每个尺度下的特征响应图
        ori_maps = {}  # 用于存储相应尺度下的方向图
        # 遍历下采样金字塔中的每一层图像
        for (j, down_image) in enumerate(pyramid):  ## Pyramid is downsampling images.
            key_idx = j + 1 + self.upsampled_levels
            # 调用 _obtain_feature_maps 方法，使用 model1 对当前下采样图像 down_image 进行特征响应和方向的计算，并将结果存入 score_maps 和 ori_maps 字典中。
            score_maps, ori_maps = self._obtain_feature_maps(model1, down_image, key_idx, score_maps, ori_maps)

        if self.upsampled_levels:  # 检查是否存在上采样层，遍历上采样金字塔中的图像
            for j, up_image in enumerate(up_pyramid):  ## Upsample levels is for upsampling images.
                key_idx = j + 1
                # 同样调用 _obtain_feature_maps 方法，对当前上采样图像 up_image 进行特征响应和方向计算，将结果更新到 score_maps 和 ori_maps 中
                score_maps, ori_maps = self._obtain_feature_maps(model1, up_image, key_idx, score_maps, ori_maps)

        return score_maps, ori_maps

    def _obtain_feature_maps(self, model1, im, key_idx, score_maps, ori_maps):
        """
        用于对单个尺度的图像 im 进行特征响应和方向计算。
        :param model1:检测模型
        :param im:输入的图像 im
        :param key_idx:用于生成字典的键名
        :param score_maps:得分图
        :param ori_maps:方向图
        :return:
        """

        im = torch.tensor(im).unsqueeze(0).to(torch.float32).cuda()
        # 使用传入的检测模型 model1 对图像 im 进行前向传播，得到两个输出：
        # im_scores 表示特征检测分数（响应图），ori_map 表示方向信息图。
        im_scores, ori_map = model1(im)
        # 对响应图进行处理，去除图像边界区域的响应值
        im_scores = geo_tools.remove_borders(im_scores[0, 0, :, :].cpu().detach().numpy(), borders=self.border_size)

        # 将处理后的响应图 im_scores 存入 score_maps 字典，键名为 'map_' 加上当前层的 key_idx（方向图同理）
        score_maps['map_' + str(key_idx)] = im_scores
        ori_maps['map_' + str(key_idx)] = ori_map

        return score_maps, ori_maps  # 返回更新后的 score_maps 和 ori_maps 字典

    # def _estimate_keypoint_coordinates(self, score_maps):
    #     """
    #    这个函数先在每个金字塔尺度下提取关键点，然后利用各自的尺度信息将坐标映射回原图，
    #    最后根据响应值对所有点进行排序，并选取前面设定数量的关键点用于后续处理。
    #     :param score_maps:
    #     :return:
    #     """
    #     im_pts = []
    #     for idx_level in range(self.levels):
    #         scale_value = (self.scale_factor_levels ** (idx_level - self.upsampled_levels))
    #         scale_factor = 1. / scale_value
    #
    #         h_scale = np.asarray([[scale_factor, 0., 0.], [0., scale_factor, 0.], [0., 0., 1.]])
    #         h_scale_inv = np.linalg.inv(h_scale)
    #         h_scale_inv = h_scale_inv / h_scale_inv[2, 2]
    #
    #         num_points_level = self.point_level[idx_level]
    #         if idx_level > 0:
    #             res_points = int(np.asarray([self.point_level[a] for a in range(0, idx_level + 1)]).sum() - len(im_pts))
    #             num_points_level = res_points
    #
    #         ## to make the output score map derive more keypoints
    #         score_map = score_maps['map_' + str(idx_level + 1)]
    #
    #         im_scores = geo_tools.apply_nms(score_map, self.nms_size)
    #         im_pts_tmp = geo_tools.get_point_coordinates(im_scores, num_points=num_points_level)
    #         im_pts_tmp = geo_tools.apply_homography_to_points(im_pts_tmp, h_scale_inv)
    #
    #         if not idx_level:
    #             im_pts = im_pts_tmp
    #         else:
    #             im_pts = np.concatenate((im_pts, im_pts_tmp), axis=0)
    #
    #     im_pts = im_pts[(-1 * im_pts[:, 3]).argsort()]
    #     im_pts = im_pts[:self.num_points]
    #
    #     return im_pts

    # -----------------------------------------------------------------------
    def _estimate_keypoint_coordinates(self, score_maps):
        """
        这个函数先在每个金字塔尺度下提取关键点，然后利用各自的尺度信息将坐标映射回原图，
        最后根据响应值对所有点进行排序，并选取前面设定数量的关键点用于后续处理。
        修改后，除了返回 im_pts（关键点的坐标和其它信息）外，还单独返回关键点得分。

        :param score_maps: 包含多尺度关键点响应图的字典
        :return: im_pts: 各关键点的完整信息矩阵
                 keypoint_scores: 单独保存的各关键点的得分数组
        """
        im_pts = []
        for idx_level in range(self.levels):
            scale_value = self.scale_factor_levels ** (idx_level - self.upsampled_levels)
            scale_factor = 1. / scale_value

            h_scale = np.asarray([[scale_factor, 0., 0.],
                                  [0., scale_factor, 0.],
                                  [0., 0., 1.]])
            h_scale_inv = np.linalg.inv(h_scale)
            h_scale_inv = h_scale_inv / h_scale_inv[2, 2]

            num_points_level = self.point_level[idx_level]
            if idx_level > 0:
                res_points = int(np.asarray([self.point_level[a] for a in range(0, idx_level + 1)]).sum() - len(im_pts))
                num_points_level = res_points

            # 从字典中获取当前尺度的响应图，并对响应图应用非极大值抑制（NMS）
            score_map = score_maps['map_' + str(idx_level + 1)]
            im_scores = geo_tools.apply_nms(score_map, self.nms_size)
            im_pts_tmp = geo_tools.get_point_coordinates(im_scores, num_points=num_points_level)
            im_pts_tmp = geo_tools.apply_homography_to_points(im_pts_tmp, h_scale_inv)

            if idx_level == 0:
                im_pts = im_pts_tmp
            else:
                im_pts = np.concatenate((im_pts, im_pts_tmp), axis=0)

        # 根据关键点得分（假设存储在第4列，即索引3）降序排序
        im_pts = im_pts[(-1 * im_pts[:, 3]).argsort()]
        im_pts = im_pts[:self.num_points]

        # 提取关键点得分信息（复制一份防止后续修改干扰）
        keypoint_scores = im_pts[:, 3].copy()

        return im_pts, keypoint_scores

    # ------------------------------------------------------------------------------------------
    ## convert orientation histogram to orientation values
    def _estimate_orientations(self, im_pts, ori_maps):
        """
        这个函数用于根据方向图（ori_maps）为已经提取的关键点（im_pts）分配方向信息，最终返回带有方向信息的关键点及所有方向值
        :param im_pts:
        :param ori_maps:
        :return:
        """
        ori_map = ori_maps['map_' + str(1 + self.upsampled_levels)]  ## original_image_size

        bin_size, h, w = ori_map.shape[1:]
        im_pts = check_coorinates_in_image(im_pts, w, h)

        ori_values = obtain_orientation_value_map(ori_map, mode='argmax') * 360 / bin_size  ## to degree

        im_pts = assign_orientations_to_keypoints(im_pts, ori_values)

        return im_pts, ori_values

    def _extract_descriptors(self, image, im_pts):
        """
        利用描述子网络（model2）从输入图像中提取关键点描述子
        :param image:预处理后的输入图像（一般是灰度图，形状为 (1, H, W)）
        :param im_pts:前面提取好的关键点数组，每个关键点至少包含 (x, y) 坐标以及尺度信息（第3列）
        :return:
        """
        descriptors = []  # 初始化一个空列表，用于存储后续提取的描述子

        # 遍历关键点，每次处理 10000 个关键点（设定的批次大小），通过 idx_desc_batch 索引分批进行描述子提取
        for idx_desc_batch in range(int(len(im_pts) / 10000 + 1)):
            # 根据当前批次索引，从 im_pts 中取出当前批次的关键点集合，存入 points_batch
            points_batch = im_pts[idx_desc_batch * 10000: (idx_desc_batch + 1) * 10000]

            if not len(points_batch):
                break

            # 提取当前批次中所有关键点的 (x, y) 坐标
            kpts_coord = torch.tensor(points_batch[:, :2]).to(torch.float32).cuda()
            # 构造一个与当前批次关键点数量相同的一维张量，全为 0。这通常用于描述子提取时指示每个关键点所属的图像编号（这里所有点来自同一图像）
            kpts_batch = torch.zeros(len(points_batch)).to(torch.float32).cuda()
            # 将输入图像转换为 PyTorch 张量，并通过 unsqueeze(0) 增加一个批次维度，使其形状符合描述子网络要求（例如 [1, 1, H, W]）
            input_image = torch.tensor(image).unsqueeze(0).to(torch.float32).cuda()
            # 从当前批次的关键点中提取尺度信息
            kpts_scale = torch.tensor(points_batch[:, 2] * self.desc_scale_factor).to(torch.float32).cuda()

            # 调用辅助函数 build_patch_extraction（位于 desc_aux 模块中），根据关键点坐标、批次信息、输入图像和关键点尺度，从图像中提取对应的局部 patch（图像小块）
            patch_batch = desc_aux.build_patch_extraction(kpts_coord, kpts_batch, input_image, kpts_scale)
            # 将提取的 patch_batch 重新调整形状，使得每个 patch 都有形状 (1, 32, 32)（这里 1 表示单通道）
            patch_batch = torch.reshape(patch_batch, (patch_batch.shape[0], 1, 32, 32))

            data_a = patch_batch.to(self.device)

            with torch.no_grad():
                # 调用描述子模型 self.model2 对提取的 patch_batch 进行前向传播，得到输出 out_a，即描述子
                out_a = self.model2(data_a)

            desc_batch = out_a.data.reshape(-1, 128)
            if idx_desc_batch == 0:
                descriptors = desc_batch
            else:
                descriptors = torch.cat([descriptors, desc_batch], axis=0)

        return descriptors.cpu().numpy()

    def _save_features(self, path, im_pts, descriptors, ori_values, save_ori_map=False):
        """
        用于将提取的关键点（im_pts）、描述子（descriptors）和方向信息（ori_values）保存到磁盘
        :param path:用于构建保存文件的子路径或文件前缀
        :param im_pts:关键点信息数组
        :param descriptors:关键点对应的描述子数组
        :param ori_values:关键点的方向信息
        :param save_ori_map:一个布尔标志，指示是否同时保存方向图（默认不保存）
        :return:
        """

        create_result_dir(os.path.join(self.save_feat_dir, path))

        file_name = os.path.join(self.save_feat_dir, path) + '.kpt'
        np.save(file_name, im_pts)

        file_name = os.path.join(self.save_feat_dir, path) + '.dsc'
        np.save(file_name, descriptors)

        if save_ori_map:
            ori_map = ori_values.squeeze().cpu().numpy()
            file_name = os.path.join(self.save_feat_dir, path) + '.orimap'
            np.save(file_name, ori_map)

    def get_save_feat_dir(self):  # 保存提取特征文件的根目录路径
        return self.save_feat_dir
    # =====================================================================
    # def extract_features_from_image(self, image, model1=None):
    #     """
    #     直接从传入的图像（numpy数组）中提取特征，而不是通过文件路径读取。
    #     如果 image 是彩色图像（形状为 (H, W, 3)），则先转换为灰度图，并增加通道维度。
    #     返回字典格式的结果，包含关键点、描述子和分数（均为 Tensor）。
    #     """
    #     # 如果没有传入 model1，则使用类中加载的模型
    #     if model1 is None:
    #         model1 = self.model1
    #
    #     # 检查是否是批次图像 (batch_size, H, W, C)
    #     if image.ndim == 4:  # 处理批次图像
    #         batch_size = image.shape[0]
    #         results = []
    #
    #         # 遍历每张图像，逐一提取特征
    #         for i in range(batch_size):
    #             img = image[i]  # 获取单张图像
    #
    #             # 如果传入的是彩色图像，则转换为灰度图，并添加通道维度
    #             if img.ndim == 3 and img.shape[2] == 3:
    #                 img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    #                 img = img[np.newaxis, :, :]
    #             elif img.ndim == 2:
    #                 img = img[np.newaxis, :, :]
    #
    #             # 归一化图像（保证数据类型为 float，并归一化到 0-1 范围）
    #             img = img.astype(float) / img.max()
    #
    #             # 计算多尺度响应图和方向图
    #             score_maps, ori_maps = self._compute_score_maps(img, model1)
    #             # 这里 _estimate_keypoint_coordinates 返回的是关键点坐标 (x, y) 和对应的分数
    #             im_pts, scores = self._estimate_keypoint_coordinates(score_maps)
    #             # 利用方向图为关键点分配方向信息
    #             im_pts, ori_values = self._estimate_orientations(im_pts, ori_maps)
    #             # 根据关键点从图像中提取描述子
    #             descriptors = self._extract_descriptors(img, im_pts)
    #
    #             # 这里我们假设选择全部关键点，即 idxs 为全部索引
    #             idxs = np.arange(im_pts.shape[0])
    #
    #             # 构造字典格式的返回值，转换为 Tensor 后返回
    #             result = {
    #                 'keypoints': torch.tensor(im_pts[:, :2]),
    #                 'scales': torch.tensor(im_pts[:, 2]),
    #                 'descriptors': torch.tensor(descriptors[idxs]),
    #                 'scores': torch.tensor(scores[idxs])
    #             }
    #
    #             results.append(result)
    #
    #         # 如果是批次图像，则返回一个批次的结果
    #         return results
    #
    #     else:  # 处理单张图像
    #         # 如果传入的是彩色图像，则转换为灰度图，并添加通道维度
    #         if image.ndim == 3 and image.shape[2] == 3:
    #             image = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    #             image = image[np.newaxis, :, :]
    #         elif image.ndim == 2:
    #             image = image[np.newaxis, :, :]
    #
    #         # 归一化图像（保证数据类型为 float，并归一化到 0-1 范围）
    #         image = image.astype(float) / image.max()
    #
    #         # 计算多尺度响应图和方向图
    #         score_maps, ori_maps = self._compute_score_maps(image, model1)
    #         # 这里 _estimate_keypoint_coordinates 返回的是关键点坐标 (x, y) 和对应的分数
    #         im_pts, scores = self._estimate_keypoint_coordinates(score_maps)
    #         # 利用方向图为关键点分配方向信息
    #         im_pts, ori_values = self._estimate_orientations(im_pts, ori_maps)
    #         # 根据关键点从图像中提取描述子
    #         descriptors = self._extract_descriptors(image, im_pts)
    #
    #         # 这里我们假设选择全部关键点，即 idxs 为全部索引
    #         idxs = np.arange(im_pts.shape[0])
    #
    #         # 构造字典格式的返回值，转换为 Tensor 后返回
    #         result = {
    #             'keypoints': torch.tensor(im_pts[:, :2]),
    #             'scales': torch.tensor(im_pts[:, 2]),
    #             'descriptors': torch.tensor(descriptors[idxs]),
    #             'scores': torch.tensor(scores[idxs])
    #         }
    #
    #         return result

    def extract_features_from_image(self, image, model1=None):
        """
        直接从传入的图像（numpy数组）中提取特征，而不是通过文件路径读取。
        如果 image 是彩色图像（形状为 (H, W, 3)），则先转换为灰度图，并增加通道维度。
        返回字典格式的结果，包含关键点、描述子和分数（均为 Tensor）。
        """
        # 如果没有传入 model1，则使用类中加载的模型
        if model1 is None:
            model1 = self.model1

        # 检查是否是批次图像 (batch_size, H, W, C)
        if image.ndim == 4:  # 处理批次图像
            batch_size = image.shape[0]
            results = []

            # 遍历每张图像，逐一提取特征
            for i in range(batch_size):
                img = image[i]  # 获取单张图像

                # 如果传入的是彩色图像，则转换为灰度图，并添加通道维度
                if img.ndim == 3 and img.shape[2] == 3:
                    img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
                    img = img[np.newaxis, :, :]
                elif img.ndim == 2:
                    img = img[np.newaxis, :, :]

                # 归一化图像（保证数据类型为 float，并归一化到 0-1 范围）
                img = img.astype(float) / img.max()

                # 计算多尺度响应图和方向图
                score_maps, ori_maps = self._compute_score_maps(img, model1)
                # 这里 _estimate_keypoint_coordinates 返回的是关键点坐标 (x, y) 和对应的分数
                im_pts, scores = self._estimate_keypoint_coordinates(score_maps)
                # 利用方向图为关键点分配方向信息
                im_pts, ori_values = self._estimate_orientations(im_pts, ori_maps)
                # 根据关键点从图像中提取描述子
                descriptors = self._extract_descriptors(img, im_pts)

                # 这里我们假设选择全部关键点，即 idxs 为全部索引
                idxs = np.arange(im_pts.shape[0])

                # 构造字典格式的返回值，转换为 Tensor 后返回
                result = {
                    'keypoints': torch.tensor(im_pts[:, :2]),
                    'scales': torch.tensor(im_pts[:, 2]),
                    'descriptors': torch.tensor(descriptors[idxs]),
                    'scores': torch.tensor(scores[idxs]),
                    'ori_values': torch.tensor(ori_values),  # 加入方向信息
                    'score_maps': score_maps  # 添加 score_maps
                }

                results.append(result)

            # 如果是批次图像，则返回一个批次的结果
            return results

        else:  # 处理单张图像
            # 如果传入的是彩色图像，则转换为灰度图，并添加通道维度
            if image.ndim == 3 and image.shape[2] == 3:
                image = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
                image = image[np.newaxis, :, :]
            elif image.ndim == 2:
                image = image[np.newaxis, :, :]

            # 归一化图像（保证数据类型为 float，并归一化到 0-1 范围）
            image = image.astype(float) / image.max()

            # 计算多尺度响应图和方向图
            score_maps, ori_maps = self._compute_score_maps(image, model1)
            # 这里 _estimate_keypoint_coordinates 返回的是关键点坐标 (x, y) 和对应的分数
            im_pts, scores = self._estimate_keypoint_coordinates(score_maps)
            # 利用方向图为关键点分配方向信息
            im_pts, ori_values = self._estimate_orientations(im_pts, ori_maps)
            # 根据关键点从图像中提取描述子
            descriptors = self._extract_descriptors(image, im_pts)

            # 这里我们假设选择全部关键点，即 idxs 为全部索引
            idxs = np.arange(im_pts.shape[0])

            # 构造字典格式的返回值，转换为 Tensor 后返回
            result = {
                'keypoints': torch.tensor(im_pts[:, :2]),
                'scales': torch.tensor(im_pts[:, 2]),
                'descriptors': torch.tensor(descriptors[idxs]),
                'scores': torch.tensor(scores[idxs]),
                'ori_values': torch.tensor(ori_values),  # 加入方向信息
                'score_maps': score_maps  # 添加 score_maps
            }

            return result

    # =========================================================================