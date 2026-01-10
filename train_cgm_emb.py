import torch
import torch.nn as nn
from src.cgm_emb_model import CGM_EMB_MODEL
from utils.dataloader import Dataset_WM_NORM
# from torch.utils.data import DataLoader
import random


def main():
    dataset_path = 'encoded_data/dataset_all.pt'
    input_len = 288
    pred_len_for_dataset = 60 + 24
    train_dataset = Dataset_WM_NORM(
        data_path=dataset_path,
        batch_size=1,
        cgm_len=input_len,
        pred_len=pred_len_for_dataset,  # Pass pred_len to extract only future predictions (pred_dim), excluding label_len overlap
        scale=True,
    )
    obs = train_dataset.obs[:,:,0].squeeze(-1).to(torch.float16)
    pred = train_dataset.pred.to(torch.float16) # (N, pred_len, 1)
    model = CGM_EMB_MODEL(obs, freeze=True)
    batch_size = obs.shape[0]

    k = 5
    idx = random.sample(range(0, batch_size), k)
    print(f"randomly picked {k} unique indices: {idx}")

    input_x = obs[idx]
    print(f"    picked input_x.shape={input_x.shape}")
    result_indices = model(input_x)
    print(f"    result_indices = {result_indices}")


if __name__ == "__main__":
    main()