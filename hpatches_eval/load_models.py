import torch

from training.model.MTLDesc.MTLDesc import build_mtldesc_dense_descriptor, \
    build_mtldesc_patch_descriptor
from training.model.DKD_Net import DKD_Net
from training.model.hardnet_pytorch import HardNet
from training.model.sosnet_pytorch import SOSNet32x32
from training.model.hynet_pytorch import HyNet
from collections import OrderedDict
import os
def remap_state_dict(state_dict):
    new_state_dict = {}
    for k, v in state_dict.items():
        # 如果有 "module.keypoint_detector." 前缀，就去掉它
        if k.startswith("module.keypoint_detector."):
            k = k.replace("module.keypoint_detector.", "")
        # 如果有 "keypoint_detector." 前缀，就去掉它
        elif k.startswith("keypoint_detector."):
            k = k.replace("keypoint_detector.", "")
        # 如果有 "module." 前缀，就去掉它
        elif k.startswith("module."):
            k = k.replace("module.", "")
        new_state_dict[k] = v
    return new_state_dict
def load_detector(args, device):
    model1 = None

    if args.load_dir != '':
        args.group_size, args.dim_first, args.dim_second, args.dim_third = model_parsing(args)
        model1 = DKD_Net(args, device)
        checkpoint = torch.load(args.load_dir, map_location=device)
        remapped = remap_state_dict(checkpoint)
        model1.load_state_dict(remapped, strict=False)
        model1.export()
        model1.eval()
        model1.to(device) ## use GPU

    return model1
_PRETRAIN_ROOT = '/code/xdb/自己代码复现/DKD_Net/trained_models/pretrained_nets'
def load_descriptor(args, device):
    # Define Pytorch HardNet
    if args.descriptor == "hardnet":
        model2 = HardNet()
        checkpoint = torch.load('/code/xdb/自己代码复现/DKD_Net/trained_models/pretrained_nets/HardNet++.pth')
        model2.load_state_dict(checkpoint['state_dict'])
        model2.eval()
        model2.to(device)        
    # # Define Pytorch SOSNet
    elif args.descriptor == "sosnet":
        model2 = SOSNet32x32()
        net_name = "liberty"
        model2.load_state_dict(torch.load(os.path.join('/code/xdb/自己代码复现/DKD_Net/trained_models/pretrained_nets/sosnet-weights',"sosnet-32x32-"+net_name+".pth")))
        model2.eval()
        model2.to(device)
    # # Define Pytorch HyNet
    elif args.descriptor == "hynet":
        model2 = HyNet()
        model2.load_state_dict(torch.load(os.path.join('/code/xdb/自己代码复现/DKD_Net/trained_models/pretrained_nets/HyNet_LIB.pth')))
        model2.eval()
        model2.to(device)
    elif args.descriptor in ("mtdesc", "mtdesc_dense"):
        ckpt_path = os.path.join(_PRETRAIN_ROOT, "mtdesc.pt")
        model2 = build_mtldesc_dense_descriptor(ckpt_path, device)  # ← 整图 + 采样
        return model2



    else:
        raise NotImplementedError
        
    return model2



## Load our model
def model_parsing(args):
    group_size = args.load_dir.split('_group')[1].split('_')[0]
    dim_first = args.load_dir.split('_f')[1].split('_')[0]
    dim_second = args.load_dir.split('_s')[1].split('_')[0]
    dim_third = args.load_dir.split('_t')[1].split('.log')[0]        

    return int(group_size), int(dim_first), int(dim_second), int(dim_third)



