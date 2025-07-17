# -*- coding:utf-8 -*-
"""
@Time: 2024/12/4 10:58
@Author: XiankeQiang
@File: args.py
"""
import argparse
import argparse
def args_parser():
    parser = argparse.ArgumentParser(description="Train an object detector")
    parser.add_argument('--dataset_name', type=str, choices=['cifar10', 'cifar100','tinyimage'], help='Dataset Name')
    parser.add_argument('--alpha', type=float, default=0.5, help='Dirichlet alpha')
    parser.add_argument('--input_size',  type=int, default= 224, help='Input size --> (input_size, input_size), default : 224')
    parser.add_argument('--num_workers',  type=int, default= 4, help='Number of workers for dataloaders, default : 8')
    parser.add_argument('--num_clients',  type=int, default= 100, help='Number of Clients, default : 6')
    parser.add_argument('--num_selected_clients', type=int, default=10, help='Number of Selected Clients, default : 6')
    parser.add_argument('--model_name', type=str, default= 'vit_base_patch32_224', help='Model name from timm library, default: vit_base_r50_s16_224')
    parser.add_argument('--model_weights_path', type=str, default='./vit_models/cifar10', help='Path to the model weights file')
    # parser.add_argument('--pretrained', type=bool, default= True, help='Pretrained weights flag, default: False')
    parser.add_argument('--pretrained', type=str, choices=['True', 'False'], default='True',
                        help='Pretrained weights flag, default: True')
    parser.add_argument('--batch_size',  type=int, default= 64, help='Batch size, default : 32')
    parser.add_argument('--cut_layer',  type=int, default= 2, help='Cut layer, default : 2')
    parser.add_argument('--Rounds',  type=int, default= 50, help='Number of Rounds, default : 200')
    parser.add_argument('--opt_name', type=str, choices=['Adam','SGD'], default = 'Adam', help='Optimizer name, only ADAM optimizer is available')
    parser.add_argument('--lr',  type=float, default= 0.1, help='Learning rate, default : 1e-4')
    parser.add_argument('--save_every_epochs',  type=int, default= 10, help='Save metrics every this number of epochs, default: 10')
    parser.add_argument('--seed',  type=int, default= 105, help='Seed, default: 105')
    parser.add_argument('--base_dir', type=str, default= "./data", help='')
    parser.add_argument('--root_dir', type=str, default= None, help='')
    parser.add_argument('--csv_file_path', type=str, default=None, help='')
    parser.add_argument('--bit_width', type=int, default=None, help='')
    parser.add_argument("--local_epoch", type=int, default=5, help='Local round before federation, default : 1')
    parser.add_argument("--mu", type=float, default=0.01, help='FedProx proximal term coefficient, default: 0.01')
    parser.add_argument('--device', type=str, default="cuda:0", help="Device to use: 'cuda:X' or 'cpu'")
    parser.add_argument('--lorarank', type=int, default=32, help="rank of lora")
    parser.add_argument('--loraalpha', type=int, default=16, help="loraalpha")
    parser.add_argument('--top_k_tokens', type=int, default=40, help="number of tokens selected per sample before quantization")
    parser.add_argument("--max_norm", type=float, default=10, help='max_norm of fedlora')

    args = parser.parse_args()
    return args
