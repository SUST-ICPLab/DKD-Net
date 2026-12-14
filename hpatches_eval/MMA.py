import os, torch,  datetime # datetime：处理日期和时间，用于生成带时间戳的字符串
from hpatches_eval.evaluation.evaluate_hpatches import HPatchesEvaluator  # 该类用于评估 HPatches 数据集上的特征匹配效果
from hpatches_eval.evaluation.extract_hpatches import MultiScaleFeatureExtractor # 用于在多尺度上从 HPatches 数据集中提取特征
import argparse

class HPatchesExtractAndEvaluate:
    """
    定义一个类，用于将特征提取和评估整合到一起，便于统一调用
    """
    def __init__(self, args, exp_name, split='debug'):
        """
        args：包含各种配置参数（如数据集路径、网络参数等）。
        exp_name：实验名称，用于区分不同实验结果。
        split：数据集划分（默认为 'debug'，在正式评估时可能为 'full'）
        """
        self.path = args.hpatches_path  # 获取 HPatches 数据集的路径


        self.extractor = MultiScaleFeatureExtractor(args, exp_name, split) # 创建一个多尺度特征提取器对象
        # 创建第一个评估器对象 evaluator1，用于评估时不使用异常点剔除
        self.evaluator1 = HPatchesEvaluator(self.path, split, args.num_points, False, outlier_threshold=5)
        # 创建第二个评估器对象 evaluator2，用于评估时使用异常点剔除
        self.evaluator2 = HPatchesEvaluator(self.path, split, args.num_points, True, outlier_threshold=5)

    def run(self, model1=None):
        """
        定义 run 方法，执行特征提取与评估过程。可选参数 model1 表示待提取特征的模型（默认为 None）。
        :param model1:
        :return:
        """
        with torch.no_grad():
            # 调用特征提取器的 extract_hpatches 方法，传入模型 model1（如果有），从 HPatches 数据集中提取多尺度特征，并将结果保存到指定目录。
            self.extractor.extract_hpatches(model1)
            print("\n================ without outlier rejection =======================")
            ret1 = self.evaluator1.compute(os.path.join(self.extractor.get_save_feat_dir(), self.path)) 
            print("\n================ with outlier rejection =======================")
            ret2 = self.evaluator2.compute(os.path.join(self.extractor.get_save_feat_dir(), self.path))  


if __name__ == "__main__":
    os.environ["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
    os.environ["CUDA_VISIBLE_DEVICES"] = '1'
    parser = argparse.ArgumentParser(description='Eval DKD_Net Architecture')
    ## basic configuration
    parser.add_argument('--data_dir', type=str, default='',  # default='path-to-ImageNet',
                        help='The root path to the data from which the synthetic dataset will be created.')
    parser.add_argument('--synth_dir', type=str, default='',
                        help='The path to save the generated sythetic image pairs.')
    parser.add_argument('--log_dir', type=str, default='trained_models/weights',
                        help='The path to save the DKD_Net weights.')
    parser.add_argument('--load_dir', type=str,
                        default='/code/xdb/自己代码复现/DKD_Net/hpatches_eval/Best_Model/DKD_Net_0327_185801_group36_f2_s2_t2.log/best_model_4.pt',
                        help='Set saved model parameters if resume training is desired.')
    parser.add_argument('--exp_name', type=str, default='DKD_Net',
                            help='Experiment name: GDD-based Keypoint Detection Network')
    ## network architecture
    parser.add_argument('--factor_scaling_pyramid', type=float, default=1.2,
                        help='The scale factor between the multi-scale pyramid levels in the architecture.')
    parser.add_argument('--group_size', type=int, default=36,
                        help='The number of groups for the group convolution.')
    parser.add_argument('--dim_first', type=int, default=2,
                        help='The number of channels of the first layer')
    parser.add_argument('--dim_second', type=int, default=2,
                        help='The number of channels of the second layer')
    parser.add_argument('--dim_third', type=int, default=2,
                        help='The number of channels of the thrid layer')
    ## network training
    parser.add_argument('--batch_size', type=int, default=16,
                        help='The batch size for training.')
    parser.add_argument('--num_epochs', type=int, default=20,
                        help='Number of epochs for training.')
    ## Loss function
    parser.add_argument('--init_initial_learning_rate', type=float, default=1e-3,
                        help='The init initial learning rate value.')
    parser.add_argument('--MSIP_sizes', type=str, default="8,16,24,32,40",
                        help='MSIP sizes.')
    parser.add_argument('--MSIP_factor_loss', type=str, default="256.0,64.0,16.0,4.0,1.0",
                        help='MSIP loss balancing parameters.')
    parser.add_argument('--ori_loss_balance', type=float, default=100.,
                        help='')
    ## Dataset generation
    parser.add_argument('--patch_size', type=int, default=192,
                        help='The patch size of the generated dataset.')
    parser.add_argument('--max_angle', type=int, default=180,
                        help='The max angle value for generating a synthetic view to train DKD_Net.')
    parser.add_argument('--min_scale', type=float, default=1.0,
                        help='The min scale value for generating a synthetic view to train DKD_Net.')
    parser.add_argument('--max_scale', type=float, default=1.0,
                        help='The max scale value for generating a synthetic view to train DKD_Net.')
    parser.add_argument('--max_shearing', type=float, default=0.0,
                        help='The max shearing value for generating a synthetic view to train DKD_Net.')
    parser.add_argument('--num_training_data', type=int, default=9000,
                        help='The number of the generated dataset.')
    parser.add_argument('--is_debugging', type=bool, default=False,
                        help='Set variable to True if you desire to train network on a smaller dataset.')
    ## For eval/inference
    parser.add_argument('--num_points', type=int, default=15000,
                        help='the number of points at evaluation time.')
    parser.add_argument('--pyramid_levels', type=int, default=5,
                        help='downsampling pyramid levels.')
    parser.add_argument('--upsampled_levels', type=int, default=0,
                        help='upsampling image levels.')
    parser.add_argument('--nms_size', type=int, default=1,
                        help='The NMS size for computing the validation repeatability.')
    parser.add_argument('--border_size', type=int, default=85,
                        help='The number of pixels to remove from the borders to compute the repeatability.6')
    ## For HPatches evaluation
    parser.add_argument('--hpatches_path', type=str, default='./eval_datasets/hpatches-sequences-release',
                        help='dataset ')
    parser.add_argument('--eval_split', type=str, default='full',
                        help='debug, view, illum, full, debug_view, debug_illum ...')
    parser.add_argument('--descriptor', type=str, default="mtdesc",
                        help='hardnet, sosnet, hynet,mtdesc')

    args = parser.parse_args()


    args.exp_name = 'eval_with_extract' + datetime.datetime.now().__format__('_%m%d_%H%M%S')
    args.eval_split = 'full'
    
    with torch.no_grad():
        hpatches_val = HPatchesExtractAndEvaluate(args, exp_name=args.exp_name, split=args.eval_split)
        hpatches_val.run()
        
