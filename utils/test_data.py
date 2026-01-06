import torch
import argparse

def main(path):
    ds = torch.load(path, weights_only=False)
    print("keys:", list(ds.keys()))
    for k in ["metadata", "cgm", "action", "pred"]:
        v = ds[k]
        print(f"{k:8s} shape: {tuple(v.shape)}, dtype: {v.dtype}, nan: {torch.isnan(v).any().item()}")
    # 抽一条 episode、一个时间步的 pred，查看维度和数值范围
    a, b = 16, 10
    sample_pred = ds["pred"][a, b]  # (pred_dim,)
    sample_cgm = ds["cgm"][a, b]
    print(f"sample pred shape: {tuple(sample_pred.shape)}")
    print("sample pred", sample_pred.flatten())
    print(f"sample cgm shape: {tuple(sample_cgm.shape)}")
    print("sample cgm", sample_cgm.flatten())

if __name__ == "__main__":
    main("/home/bml/storage/mnt/v-044d0fb740b04ad3/org/X_Life/world_model/mywm/encoded_data/dataset_2.pt")