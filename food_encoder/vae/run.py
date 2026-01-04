import os
# 设置环境变量，使用最简单的输出格式（必须在导入pytorch_lightning之前）
os.environ['PYTORCH_LIGHTNING_DISABLE_FANCY_LOGGING'] = '1'

import yaml
import argparse
import numpy as np
from pathlib import Path
from models import *
from experiment import VAEXperiment
import torch.backends.cudnn as cudnn
from pytorch_lightning import Trainer
from pytorch_lightning.loggers import TensorBoardLogger
from pytorch_lightning.callbacks import LearningRateMonitor, ModelCheckpoint
from dataset import VAEDataset
from pytorch_lightning import seed_everything
from pytorch_lightning.strategies import DDPStrategy


parser = argparse.ArgumentParser(description='Generic runner for VAE models')
parser.add_argument('--config',  '-c',
                    dest="filename",
                    metavar='FILE',
                    help =  'path to the config file',
                    default='configs/vae.yaml')

args = parser.parse_args()
with open(args.filename, 'r') as file:
    try:
        config = yaml.safe_load(file)
    except yaml.YAMLError as exc:
        print(exc)


tb_logger =  TensorBoardLogger(save_dir=config['logging_params']['save_dir'],
                               name=config['model_params']['name'],)

# For reproducibility
seed_everything(config['exp_params']['manual_seed'], True)

model = vae_models[config['model_params']['name']](**config['model_params'])
experiment = VAEXperiment(model,
                          config['exp_params'])

# Convert old gpus parameter to new accelerator/devices format for PyTorch Lightning 2.0+
trainer_params = config['trainer_params'].copy()
if 'gpus' in trainer_params:
    gpus = trainer_params.pop('gpus')
    if gpus and len(gpus) > 0 and gpus[0] != -1:
        trainer_params['accelerator'] = 'gpu'
        trainer_params['devices'] = gpus
    elif gpus and len(gpus) > 0 and gpus[0] == -1:
        trainer_params['accelerator'] = 'gpu'
        trainer_params['devices'] = -1
    else:
        trainer_params['accelerator'] = 'cpu'
        trainer_params['devices'] = 1
    pin_memory = len(gpus) != 0 and gpus[0] != -1
else:
    pin_memory = trainer_params.get('devices', 0) != 0 if 'accelerator' in trainer_params and trainer_params['accelerator'] == 'gpu' else False

data = VAEDataset(**config["data_params"], pin_memory=pin_memory)

data.setup()

runner = Trainer(logger=tb_logger,
                 callbacks=[
                     LearningRateMonitor(),
                     ModelCheckpoint(save_top_k=2, 
                                     dirpath =os.path.join(tb_logger.log_dir , "checkpoints"), 
                                     monitor= "val_loss",
                                     save_last= True),
                 ],
                 enable_progress_bar=False,  # 禁用进度条，使用普通print输出
                 enable_model_summary=False,  # 禁用模型摘要（可能包含特殊字符）
                 strategy=DDPStrategy(find_unused_parameters=False),
                 **trainer_params)


Path(f"{tb_logger.log_dir}/Samples").mkdir(exist_ok=True, parents=True)
Path(f"{tb_logger.log_dir}/Reconstructions").mkdir(exist_ok=True, parents=True)


print(f"Training {config['model_params']['name']}")
runner.fit(experiment, datamodule=data)