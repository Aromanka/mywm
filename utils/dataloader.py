import os
import numpy as np
import pandas as pd
import glob
import re
import torch
import pickle
import hashlib
from torch.utils.data import Dataset
from utils.timefeatures import time_features
from data_provider.m4 import M4Dataset, M4Meta
from data_provider.uea import subsample, interpolate_missing, Normalizer
# from sktime.utils import load_data
import warnings
# from sklearn.preprocessing import StandardScaler
from sklearn.preprocessing import StandardScaler
from utils.tools import CGM_data_transform_dict, CGMDataScaler

warnings.filterwarnings('ignore')


class Dataset_CGM(Dataset):
    def __init__(self, root_path, flag='train', size=None,
                 features='S', data_path='ETTh1.csv',
                 target='OT', scale=True, timeenc=0, freq='h', seasonal_patterns=None):
        # size [seq_len, label_len, pred_len]
        # info
        print(f"[CGM Dataset] Initializing with size: {size}")
        if size == None:
            self.seq_len = 24 * 4 * 4
            self.label_len = 24 * 4
            self.pred_len = 24 * 4
        else:
            self.seq_len = size[0]
            self.label_len = size[1]
            self.pred_len = size[2]
        # init
        assert flag in ['train', 'test', 'val']
        type_map = {'train': 0, 'val': 1, 'test': 2}
        self.set_type = type_map[flag]

        self.features = features
        self.target = "CGM"
        self.scale = scale
        self.timeenc = timeenc
        self.freq = freq

        self.root_path = root_path
        self.data_path = data_path
        self.__read_data__()

    def __read_data__(self):
        df_raw = pd.read_csv(os.path.join(self.root_path,
                                          self.data_path))

        # Use proportional split like Dataset_Custom: 70% train, 20% test, 10% val
        num_train = int(len(df_raw) * 0.9)
        num_test = int(len(df_raw) * 0.05)
        num_vali = len(df_raw) - num_train - num_test
        # Ensure border1s values are non-negative
        border1s = [0, max(0, num_train - self.seq_len), max(0, len(df_raw) - num_test - self.seq_len)]
        border2s = [num_train, num_train + num_vali, len(df_raw)]
        border1 = border1s[self.set_type]
        border2 = border2s[self.set_type]

        if self.features == 'M' or self.features == 'MS':
            cols_data = df_raw.columns[1:]
            df_data = df_raw[cols_data]
        elif self.features == 'S':
            df_data = df_raw[[self.target]]

        if self.scale:
            self.scaler = CGMDataScaler()            
            data = self.scaler.transform(df_data.values)
        else:
            data = df_data.values

        df_stamp = df_raw[['date']][border1:border2]
        df_stamp['date'] = pd.to_datetime(df_stamp.date)
        if self.timeenc == 0:
            df_stamp['month'] = df_stamp.date.apply(lambda row: row.month, 1)
            df_stamp['day'] = df_stamp.date.apply(lambda row: row.day, 1)
            df_stamp['weekday'] = df_stamp.date.apply(lambda row: row.weekday(), 1)
            df_stamp['hour'] = df_stamp.date.apply(lambda row: row.hour, 1)
            df_stamp['minute'] = df_stamp.date.apply(lambda row: row.minute, 1)
            data_stamp = df_stamp.drop(['date'], 1).values
        elif self.timeenc == 1:
            data_stamp = time_features(pd.to_datetime(df_stamp['date'].values), freq=self.freq)
            data_stamp = data_stamp.transpose(1, 0)

        self.data_x = data[border1:border2]
        self.data_y = data[border1:border2]
        self.data_stamp = data_stamp

        print(f"[CGM Dataset] Data loaded: type={type(self.data_x)}, shape={self.data_x.shape}")
        print(f"[CGM Dataset] Split info: border1={border1}, border2={border2}, set_type={self.set_type}")
        print(f"[CGM Dataset] Sequence params: seq_len={self.seq_len}, label_len={self.label_len}, pred_len={self.pred_len}")
        print(f"[CGM Dataset] Dataset length: {len(self.data_x) - self.seq_len - self.pred_len + 1}")

    def __getitem__(self, index):
        s_begin = index
        s_end = s_begin + self.seq_len
        r_begin = s_end - self.label_len
        r_end = r_begin + self.label_len + self.pred_len

        seq_x = self.data_x[s_begin:s_end]
        seq_y = self.data_y[r_begin:r_end]
        seq_x_mark = self.data_stamp[s_begin:s_end]
        seq_y_mark = self.data_stamp[r_begin:r_end]

        return seq_x, seq_y, seq_x_mark, seq_y_mark
