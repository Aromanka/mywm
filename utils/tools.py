import numpy as np
import torch
import os
import matplotlib.pyplot as plt
import seaborn as sns
import torch.nn as nn
import torch.nn.functional as F


def transfer_weights(weights_path, model, exclude_head=True, device='cpu'):
    # Normalize path to handle torch serialization issues
    weights_path = os.path.abspath(str(weights_path))
    checkpoint = torch.load(weights_path, map_location=device)
    
    # Handle different checkpoint formats
    if isinstance(checkpoint, dict) and 'model_state_dict' in checkpoint:
        new_state_dict = checkpoint['model_state_dict']
    elif isinstance(checkpoint, dict) and 'world_model' in checkpoint:
        new_state_dict = checkpoint['world_model']
    elif isinstance(checkpoint, dict):
        # If checkpoint is already a state dict
        new_state_dict = checkpoint
    else:
        raise ValueError(f"Unexpected checkpoint format from {weights_path}")

    matched_layers = 0
    unmatched_layers = []
    for name, param in model.state_dict().items():
        if exclude_head and 'head' in name: continue
        if name in new_state_dict:
            matched_layers += 1
            input_param = new_state_dict[name]
            if input_param.shape == param.shape:
                param.copy_(input_param)
            else:
                unmatched_layers.append(name)
        else:
            unmatched_layers.append(name)
            pass # these are weights that weren't in the original model, such as a new head
    if matched_layers == 0:
        raise Exception("No shared weight names were found between the models")
    else:
        if len(unmatched_layers) > 0:
            print(f'check unmatched_layers: {unmatched_layers}')
        else:
            print(f"weights from {weights_path} successfully transferred!\n")
    model = model.to(device)
    return model