import timm
import matplotlib
import torch
import os
import numpy as np
from torch import nn
from pandas import DataFrame
import random
from torch.utils.data import Subset, DataLoader
from dataset import Cifar10Set, create_iid_data_distribution, create_non_iid_data_distribution, Cifar100Set, TinyImageNetSet
matplotlib.use('Agg')
from torch.optim import SGD
import copy
from peft import LoraConfig, get_peft_model
from models.FedAvg import  extract_lora_weights, update_lora_weights,Fedavg
from args import args_parser
from models.asflmodels import ViT_server_side, ViT_client_side
def prRed(skk): print("\033[91m {}\033[00m".format(skk))
def prGreen(skk): print("\033[92m {}\033[00m".format(skk))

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
program = f"3-SL_{args.lorarank}lora_{args.model_name}_{args.pretrained}_{args.cut_layer}cut_{args.dataset_name}ds_{args.Rounds}r_{args.local_epoch}ep_{args.lr}lr_{args.batch_size}bs_{args.alpha}a_{args.num_selected_clients}client_{args.bit_width}bit"
print(f"---------{program}----------")  # this is to identify the program in the slurm outputs files

def calculate_accuracy(fx, y):
    preds = fx.max(1, keepdim=True)[1]
    correct = preds.eq(y.view_as(preds)).sum()
    acc = 100.00 * correct.float() / preds.shape[0]
    return acc

def train_server(fx_client, y, l_epoch_count, l_epoch, idx, len_batch):
    global net_glob_server, criterion, device, batch_acc_train, batch_loss_train, l_epoch_check, fed_check
    global loss_train_collect, acc_train_collect, count1, acc_avg_all_user_train, loss_avg_all_user_train, idx_collect
    global loss_train_collect_user, acc_train_collect_user

    net_glob_server.train()
    optimizer_server = SGD(net_glob_server.parameters(), lr=args.lr, momentum=0.9)#torch.optim.Adam(net_glob_server.parameters(), lr=args.lr)
    optimizer_server.zero_grad()

    fx_client = fx_client.to(device)
    y = y.to(device)

    fx_server = net_glob_server(fx_client.to(torch.float))
    loss = criterion(fx_server, y)

    acc = calculate_accuracy(fx_server, y)

    # --------backward prop--------------
    loss.backward()
    dfx_client = fx_client.grad.clone().detach()
    optimizer_server.step()
    batch_loss_train.append(loss.item())
    batch_acc_train.append(acc.item())

    # server-side model net_glob_server is global so it is updated automatically in each pass to this function
    # count1: to track the completion of the local batch associated with one client
    count1 += 1
    if count1 == len_batch:
        acc_avg_train = sum(batch_acc_train) / len(batch_acc_train)  # it has accuracy for one batch
        loss_avg_train = sum(batch_loss_train) / len(batch_loss_train)

        batch_acc_train = []
        batch_loss_train = []
        count1 = 0

        prRed('Client{} Train => Local Epoch: {} \tAcc: {:.3f} \tLoss: {:.4f}'.format(idx, l_epoch_count, acc_avg_train,
                                                                                      loss_avg_train))

        # If one local epoch is completed, after this a new client will come
        if l_epoch_count == l_epoch - 1:

            l_epoch_check = True  # for evaluate_server function - to check local epoch has hitted

            acc_avg_train_all = acc_avg_train
            loss_avg_train_all = loss_avg_train

            # accumulate accuracy and loss for each new user
            loss_train_collect_user.append(loss_avg_train_all)
            acc_train_collect_user.append(acc_avg_train_all)

            # collect the id of each new user
            if idx not in idx_collect:
                idx_collect.append(idx)
                # print(idx_collect)

        # This is to check if all users are served for one round --------------------
        global selcted_idx_users
        # print(idx_collect, selcted_idx_users)
        if len(idx_collect) == len(selcted_idx_users):
            fed_check = True  # for evaluate_server function  - to check fed check has hitted

            idx_collect = []

            acc_avg_all_user_train = sum(acc_train_collect_user) / len(acc_train_collect_user)
            loss_avg_all_user_train = sum(loss_train_collect_user) / len(loss_train_collect_user)

            loss_train_collect.append(loss_avg_all_user_train)
            acc_train_collect.append(acc_avg_all_user_train)

            acc_train_collect_user = []
            loss_train_collect_user = []

    # send gradients to the client
    return dfx_client

# SL Server-side functions associated with Testing
def evaluate_server(fx_client, y, idx, len_batch, ell):
    global net_glob_server, criterion, batch_acc_test, batch_loss_test
    global loss_test_collect, acc_test_collect, count2, acc_avg_train_all, loss_avg_train_all, l_epoch_check, fed_check
    global loss_test_collect_user, acc_test_collect_user, acc_avg_all_user_train, loss_avg_all_user_train

    net_glob_server.eval()

    with torch.no_grad():
        fx_client = fx_client.to(device)
        y = y.to(device)
        # print("247",net_glob_server)
        # ---------forward prop-------------
        fx_server = net_glob_server(fx_client)

        # calculate loss
        loss = criterion(fx_server, y)
        # calculate accuracy
        acc = calculate_accuracy(fx_server, y)

        batch_loss_test.append(loss.item())
        batch_acc_test.append(acc.item())

        count2 += 1
        if count2 == len_batch:
            acc_avg_test = sum(batch_acc_test) / len(batch_acc_test)
            loss_avg_test = sum(batch_loss_test) / len(batch_loss_test)

            batch_acc_test = []
            batch_loss_test = []
            count2 = 0

            prGreen('Client{} Test =>                   \tAcc: {:.3f} \tLoss: {:.4f}'.format(idx, acc_avg_test,
                                                                                             loss_avg_test))

            # if a local epoch is completed
            if l_epoch_check:
                l_epoch_check = False

                # Store the last accuracy and loss
                acc_avg_test_all = acc_avg_test
                loss_avg_test_all = loss_avg_test

                loss_test_collect_user.append(loss_avg_test_all)
                acc_test_collect_user.append(acc_avg_test_all)

            # if all users are served for one round ----------
            if fed_check:
                fed_check = False
                acc_avg_all_user = sum(acc_test_collect_user) / len(acc_test_collect_user)
                loss_avg_all_user = sum(loss_test_collect_user) / len(loss_test_collect_user)

                loss_test_collect.append(loss_avg_all_user)
                acc_test_collect.append(acc_avg_all_user)
                acc_test_collect_user = []
                loss_test_collect_user = []

                print("====================== SERVER V1==========================")
                print(' Train: Round {:3d}, Avg Accuracy {:.3f} | Avg Loss {:.3f}'.format(ell, acc_avg_all_user_train,
                                                                                          loss_avg_all_user_train))
                print(' Test: Round {:3d}, Avg Accuracy {:.3f} | Avg Loss {:.3f}'.format(ell, acc_avg_all_user,
                                                                                         loss_avg_all_user))
                print("==========================================================")

    return

# selected for training
class Client(object):
    def __init__(self, idx, lr, device, user_trainset=None, testing_set=None, local_ep=1):
        self.idx = idx
        self.device = device
        self.lr = lr
        self.local_ep = local_ep
        self.selected = False  # This round whether selected
        self.ldr_train = DataLoader(user_trainset, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers) #DataLoader(user_trainset, batch_size=args.batch_size, shuffle=True)
        self.ldr_test = DataLoader(testing_set, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers)


    def train(self, net):
        net.train()
        optimizer_client = SGD(net.parameters(), lr=self.lr, momentum=0.9)# torch.optim.Adam(net.parameters(), lr=self.lr)

        for iter in range(self.local_ep):
            len_batch = len(self.ldr_train)
            for batch_idx, (images, labels) in enumerate(self.ldr_train):
                # print("113",images.shape)
                images, labels = images.to(self.device), labels.to(self.device)
                optimizer_client.zero_grad()
                # ---------forward prop-------------
                fx = net(images)

                client_fx = fx.clone().detach().requires_grad_(True)

                dfx = train_server(client_fx, labels, iter, self.local_ep, self.idx, len_batch)

                fx.backward(dfx)
                optimizer_client.step()
                # scheduler_client.step()

            # prRed('Client{} Train => Epoch: {}'.format(self.idx, ell))

        return net.state_dict()

    def evaluate(self, net, ell):
        net.eval()

        with torch.no_grad():
            len_batch = len(self.ldr_test)
            for batch_idx, (images, labels) in enumerate(self.ldr_test):
                images, labels = images.to(self.device), labels.to(self.device)
                # ---------forward prop-------------
                fx = net(images)

                # Sending activations to server
                evaluate_server(fx, labels, self.idx, len_batch, ell)

            # prRed('Client{} Test => Epoch: {}'.format(self.idx, ell))

        return

def compare_lora_weights(pre_weights, post_weights):
    changes = {}
    for name, pre_weight in pre_weights.items():
        if name in post_weights:
            change = torch.abs(post_weights[name] - pre_weight).sum().item()
            changes[name] = change
    return changes

if __name__ == '__main__':

    if args.dataset_name == 'cifar10':
        num_classes = 10
        training_set, testing_set = Cifar10Set(input_size= args.input_size, batch_size = args.batch_size, base_dir= args.base_dir, num_workers=args.num_workers)
        num_channels = 3
    elif args.dataset_name == 'cifar100':
        num_classes = 100
        training_set, testing_set = Cifar100Set(input_size= args.input_size, batch_size = args.batch_size, base_dir= args.base_dir, num_workers=args.num_workers)
        num_channels = 3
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
    
    config_client = LoraConfig(
        r=args.lorarank,  # LoRA rank
    )
    config_server = LoraConfig(
        r=args.lorarank,
    )
    ViT_client_side_model = ViT_client_side(vit, split_layer=args.cut_layer)
    ViT_server_side_model = ViT_server_side(vit, split_layer=args.cut_layer, num_classes=num_classes)

    net_glob_client = get_peft_model(ViT_client_side_model, config_client).to(device)
    net_glob_server = get_peft_model(ViT_server_side_model, config_server).to(device)
    ini_client_lora_model_dict = copy.deepcopy(extract_lora_weights(net_glob_client.state_dict()))

    loss_train_collect = []
    acc_train_collect = []
    loss_test_collect = []
    acc_test_collect = []
    batch_acc_train = []
    batch_loss_train = []
    batch_acc_test = []
    batch_loss_test = []

    criterion = nn.CrossEntropyLoss()
    count1 = 0
    count2 = 0
    acc_avg_all_user_train = 0
    loss_avg_all_user_train = 0
    loss_train_collect_user = []
    acc_train_collect_user = []
    loss_test_collect_user = []
    acc_test_collect_user = []

    # client idx collector
    idx_collect = []
    l_epoch_check = False
    fed_check = False

    for iter in range(args.Rounds):
        selcted_idx_users = np.random.choice(range(args.num_clients), args.num_selected_clients, replace=False)
        for idx in selcted_idx_users:
            user_trainset = Subset(training_set, user_data_indices[idx])
            local = Client(idx, args.lr, device, user_trainset, testing_set, local_ep=args.local_epoch)

            client_lora_model = copy.deepcopy(net_glob_client).to(device)
            w_client = local.train(client_lora_model)
            local.evaluate(client_lora_model, ell=iter)

            ini_client_lora_model_dict = extract_lora_weights(w_client)
            update_lora_weights(net_glob_client,copy.deepcopy(ini_client_lora_model_dict)) #

        print("Training and Evaluation completed!")
        round_process = [i for i in range(1, len(acc_train_collect) + 1)]
        # 创建 DataFrame
        df = DataFrame({
            'round': round_process,
            'acc_train': acc_train_collect,
            'acc_test': acc_test_collect,
            "loss_train": loss_train_collect,
            "loss_test": loss_test_collect
        })

        print(df)
        # 设置文件名
        file_name = program + ".csv"
        # 保存为 CSV 文件
        output_dir = "./result/"
        os.makedirs(output_dir, exist_ok=True)  # 确保输出目录存在
        df.to_csv(os.path.join(output_dir, file_name), index=False)

        save_dir = './checkpoints/SL-Lora/'
        os.makedirs(save_dir, exist_ok=True)  # 确保输出目录存在
        if (iter+1) % 50 == 0 and iter > 0:
            checkpoint_path = os.path.join(save_dir, f"{iter+1}iter_net_glob_server_{args.cut_layer}cut.pth")
            torch.save(net_glob_client.state_dict(), checkpoint_path)
            print(f"模型权重已保存至 {checkpoint_path}")
            checkpoint_path = os.path.join(save_dir, f"{iter+1}iter_net_glob_client_{args.cut_layer}cut.pth")
            torch.save(net_glob_server.state_dict(), checkpoint_path)
            print(f"模型权重已保存至 {checkpoint_path}")

