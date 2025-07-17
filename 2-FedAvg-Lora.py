import matplotlib
import torch
import os
from torch import nn
from pandas import DataFrame
import random
from torch.utils.data import Subset, DataLoader
import timm
from dataset import Cifar10Set,create_iid_data_distribution, create_non_iid_data_distribution, Cifar100Set, TinyImageNetSet
matplotlib.use('Agg')
from torch.optim import SGD
import copy
from peft import LoraConfig, get_peft_model
from models.FedAvg import extract_lora_weights, update_lora_weights, Fedavg
from args import args_parser
def prRed(skk): print("\033[91m {}\033[00m".format(skk))
def prGreen(skk): print("\033[92m {}\033[00m".format(skk))
import torch.nn.functional as F
import numpy as np
args = args_parser()
SEED = args.seed
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)
torch.cuda.manual_seed(SEED)
if torch.cuda.is_available():
    torch.backends.cudnn.deterministic = True
    print(torch.cuda.get_device_name(0))
device = args.device
program = f"2-FedAvg_{args.lorarank}lora_{args.model_name}_{args.pretrained}_{args.cut_layer}cut_{args.dataset_name}ds_{args.Rounds}r_{args.local_epoch}ep_{args.lr}lr_{args.batch_size}bs_{args.alpha}a_{args.num_selected_clients}client_{args.bit_width}bit"
print(f"---------{program}----------")  # this is to identify the program in the slurm outputs files

def calculate_accuracy(outputs, labels):
    preds = outputs.max(1, keepdim=True)[1]
    correct = preds.eq(labels.view_as(preds)).sum()
    acc = 100.0 * correct.float() / preds.shape[0]
    return acc

def mean_absolute_percentage_error(y_true, y_pred):
    mask = y_true != 0
    return (np.abs((y_true - y_pred) / np.where(mask, y_true, 1))).mean() * 100

class Client(object):
    def __init__(self, idx, lr, device, user_trainset, testing_set, local_ep=1):
        self.idx = idx
        self.device = device
        self.lr = lr
        self.local_ep = local_ep
        self.ldr_train = DataLoader(user_trainset, batch_size=args.batch_size, shuffle=True, num_workers=args.num_workers)
        self.ldr_test = DataLoader(testing_set, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers)

    def train(self, net):
        net.train()
        optimizer = SGD(net.parameters(), lr=self.lr, momentum=0.9)
        criterion = nn.CrossEntropyLoss()
        acc_lists = []
        loss_lists = []
        for epoch in range(self.local_ep):
            for batch_idx, (images, labels) in enumerate(self.ldr_train):
                images, labels = images.to(self.device), labels.to(self.device)
                optimizer.zero_grad()
                outputs = net(images)
                loss = criterion(outputs, labels)
                loss.backward()
            
                optimizer.step()
                acc = calculate_accuracy(outputs, labels)
                acc_lists.append(acc.item())
                loss_lists.append(loss.item())
            prRed(f'Client {self.idx} Train Epoch {epoch}  => Loss: {sum(loss_lists)/len(loss_lists):.4f}, Acc: {sum(acc_lists)/len(acc_lists):.3f}')
        return net.state_dict(),sum(acc_lists)/len(acc_lists),sum(loss_lists)/len(loss_lists)

    def evaluate(self, net, iter):
        net.eval()
        criterion = nn.CrossEntropyLoss()
        total_loss = 0
        total_acc = 0
        total_samples = 0
        all_labels = []
        all_preds = []
        with torch.no_grad():
            for images, labels in self.ldr_test:
                images, labels = images.to(self.device), labels.to(self.device)
                outputs = net(images)
                loss = criterion(outputs, labels)
                acc = calculate_accuracy(outputs, labels)
                total_loss += loss.item() * images.size(0)
                total_acc += acc.item() * images.size(0)
                total_samples += images.size(0)
                # 计算 RMSE, MAPE, MAE
                probs = F.softmax(outputs, dim=1)  # 归一化概率
                preds = torch.argmax(probs, dim=1)  # 预测类别
                all_preds.extend(preds.cpu().numpy())
                all_labels.extend(labels.cpu().numpy())
        avg_loss = total_loss / total_samples
        avg_acc = total_acc / total_samples

        all_labels = np.array(all_labels)
        all_preds = np.array(all_preds)
    
        prGreen(f'Client {self.idx} Test Round {iter} => Loss: {avg_loss:.4f}, Acc: {avg_acc:.3f}')
        return avg_loss, avg_acc

if __name__ == '__main__':
    if args.dataset_name == 'cifar10':
        num_classes = 10
        training_set, testing_set = Cifar10Set(input_size=args.input_size, batch_size=args.batch_size,
                                               base_dir=args.base_dir, num_workers=args.num_workers)
    elif args.dataset_name == 'cifar100':
        num_classes = 100
        training_set, testing_set = Cifar100Set(input_size=args.input_size, batch_size=args.batch_size,
                                                base_dir=args.base_dir, num_workers=args.num_workers)
    elif args.dataset_name == 'tinyimage':
        num_classes = 200  # Tiny ImageNet 一共 200 类
        training_set, testing_set = TinyImageNetSet(input_size=args.input_size,
                                                batch_size=args.batch_size,
                                                base_dir='./data/tiny-imagenet-200',
                                                num_workers=args.num_workers)
    if args.alpha==1.0:
        print(args.dataset_name)
        user_data_indices = create_iid_data_distribution(args.num_clients, args.dataset_name, dataset=training_set)
    else:
        user_data_indices = create_non_iid_data_distribution(args.alpha, args.num_clients, args.dataset_name, dataset=training_set)
    test_loader = DataLoader(testing_set, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers)

    # 1. 创建模型，不加载预训练权重
    vit = timm.create_model(args.model_name, pretrained=False, num_classes=num_classes, in_chans=3)

    # 2. 加载预训练权重（去掉 head）
    state_dict = torch.load(args.model_weights_path + f"/{args.model_name}.pth", map_location=args.device)
    vit.load_state_dict(state_dict)
    config = LoraConfig(
                r=args.lorarank, 
            )  
    net_glob_lora = get_peft_model(vit, config).to(device)
    ini_lora_model_dict = copy.deepcopy(extract_lora_weights(net_glob_lora.state_dict()))
    for name, param in net_glob_lora.named_parameters():
        if param.requires_grad:
            print(f"{name} participates in backward")

    loss_train_collect = []
    acc_train_collect = []
    loss_test_collect = []
    acc_test_collect = []

    for iter in range(args.Rounds):
        print(f"-------------------- Round {iter + 1}/{args.Rounds} --------------------")
        selected_clients = np.random.choice(range(args.num_clients), args.num_selected_clients, replace=False) #args.num_selected_clients
        client_lora_weights = []
        # 记录当前轮各客户端测试指标（可选）
        round_train_loss = []
        round_train_acc = []
        round_test_loss = []
        round_test_acc = []
        datasize_lists = []
        for idx in selected_clients:
            user_trainset = Subset(training_set, user_data_indices[idx])
            datasize_lists.append(len(user_data_indices[idx]))
            client = Client(idx, args.lr, device, user_trainset, testing_set, local_ep=args.local_epoch)
            local_model = copy.deepcopy(net_glob_lora).to(device)
            w_local,train_acc,train_loss = client.train(local_model)
            test_loss, test_acc = client.evaluate(local_model, iter + 1)
            client_lora_weights.append(extract_lora_weights(w_local))
            round_test_loss.append(test_loss)
            round_test_acc.append(test_acc)
            round_train_acc.append(train_acc)
            round_train_loss.append(train_loss)
        loss_train_collect.append(sum(round_train_loss)/len(round_train_loss))
        acc_train_collect.append(sum(round_train_acc)/len(round_train_acc))
        loss_test_collect.append(sum(round_test_loss)/len(round_test_loss))
        acc_test_collect.append(sum(round_test_acc)/len(round_test_acc))
        ini_lora_model_dict = Fedavg(client_lora_weights) #FedAvg(client_lora_weights,datasize_lists)
        update_lora_weights(net_glob_lora, copy.deepcopy(ini_lora_model_dict))


        # 保存最终全局模型和训练日志
        # torch.save(net_glob.state_dict(), global_model_path)
        rounds = list(range(1, iter+ 2))
        # 创建 DataFrame
        df = DataFrame({
            'round': rounds,
            'acc_train': acc_train_collect,
            'acc_test': acc_test_collect,
            "loss_train": loss_train_collect,
            "loss_test": loss_test_collect
        })
        output_dir = "./result/"
        os.makedirs(output_dir, exist_ok=True)
        df.to_csv(os.path.join(output_dir, program + ".csv"), index=False)

        
        save_dir = f'./checkpoints/Fedavg_{args.lorarank}lora/'
        os.makedirs(save_dir, exist_ok=True)  # 确保输出目录存在
        if (iter+1) % 50 == 0 and iter > 0:
            checkpoint_path = os.path.join(save_dir, f"{iter+1}iter_net_glob_lora_{args.cut_layer}cut.pth")
            torch.save(net_glob_lora.state_dict(), checkpoint_path)
            print(f"模型权重已保存至 {checkpoint_path}")
          
        print("Training and Evaluation completed!")
    print("Training and Evaluation completed!")
