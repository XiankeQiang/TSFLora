import torch
import copy

def extract_lora_weights(state_dict):
    # Directly work with the OrderedDict (state_dict)
    return {
        k: v.clone()
        for k, v in state_dict.items()
        if "lora_" in k or "classifier" in k  # Extract LoRA weights and classifier weights
    }


def update_lora_weights(model, lora_weights):
    """Update only the LoRA layers in the model with the given LoRA weights."""

    # Extract the model's current state_dict (model's full weights)
    model_state_dict = model.state_dict()

    # Update the model's state_dict with the new LoRA weights
    # We will update only the LoRA-specific weights, leaving the rest of the model unchanged.
    model_state_dict.update(lora_weights)

    # Load the updated state_dict back into the model, with strict=False to allow partial matching
    model.load_state_dict(model_state_dict, strict=False)  # only update LoRA layers

    return model


# def FedAvg(w, num_samples):
#     total_samples = sum(num_samples)
#     w_avg = copy.deepcopy(w[0])
#     for k in w_avg.keys():
#         if 'num_batches_tracked' in k:
#             continue
#         w_avg[k] *= num_samples[0] / total_samples
#         for i in range(1, len(w)):
#             w_avg[k] += (w[i][k] * num_samples[i] / total_samples)
#     return w_avg


def Fedavg(w):
    # 初始化全局模型为第一个客户端的模型
    w_avg = copy.deepcopy(w[0])

    # 对每个参数进行简单平均
    for k in w_avg.keys():
        if 'num_batches_tracked' in k:
            continue
        # 使用简单平均来更新每个参数
        w_avg[k] = sum([w[i][k] for i in range(len(w))]) / len(w)

    return w_avg
