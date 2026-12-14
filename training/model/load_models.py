import torch
from .DKD_Net import DKD_Net
from .hardnet_pytorch import HardNet
from .sosnet_pytorch import SOSNet32x32
from .hynet_pytorch import HyNet
import os

from collections import OrderedDict
def remap_state_dict(state_dict):
    # 兼容 torch-lightning / 自定义保存格式
    if isinstance(state_dict, dict) and 'state_dict' in state_dict:
        state_dict = state_dict['state_dict']

    new_state_dict = OrderedDict()
    for k, v in state_dict.items():
        # 仅去掉 DataParallel 的前缀
        if k.startswith("module."):
            k = k[len("module."):]
        new_state_dict[k] = v
    return new_state_dict

def load_detector(args, device):
    model1 = None
    if args.load_dir:
        args.group_size, args.dim_first, args.dim_second, args.dim_third = model_parsing(args)
        model1 = DKD_Net(args, device).to(device)

        checkpoint = torch.load(args.load_dir, map_location=device)
        remapped = remap_state_dict(checkpoint)

        missing, unexpected = model1.load_state_dict(remapped, strict=False)
        if missing or unexpected:
            print('[load_detector] missing keys:', missing)
            print('[load_detector] unexpected keys:', unexpected)

        model1.export()
        model1.eval()
    return model1


def load_descriptor(args, device):
    # Define Pytorch HardNet
    if args.descriptor == "hardnet":
        model2 = HardNet()
        checkpoint = torch.load('trained_models/pretrained_nets/HardNet++.pth')
        model2.load_state_dict(checkpoint['state_dict'])
        model2.eval()
        model2.to(device)        
    # # Define Pytorch SOSNet
    elif args.descriptor == "sosnet":
        model2 = SOSNet32x32()
        net_name = "liberty"
        model2.load_state_dict(torch.load(os.path.join('trained_models/pretrained_nets/sosnet-weights',"sosnet-32x32-"+net_name+".pth")))
        model2.eval()
        model2.to(device)
    # # Define Pytorch HyNet
    elif args.descriptor == "hynet":
        model2 = HyNet()
        model2.load_state_dict(torch.load(os.path.join('trained_models/pretrained_nets/HyNet_LIB.pth')))
        model2.eval()
        model2.to(device)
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



