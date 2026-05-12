'''Import libraires'''
import torch
import torch.backends.cudnn as cudnn
import yaml
from easydict import EasyDict
from pytorch_lightning import Trainer, seed_everything
from pytorch_lightning.loggers import TensorBoardLogger
from sklearn.model_selection import KFold
from torch.utils.data import DataLoader

from dataloader.bci_compet_fft import get_dataset
from model.new_litmodel import get_litmodel
from utils.setup_utils import (
    get_device,
)
from utils.training_utils import get_callbacks

'''Argparse'''
import argparse

parser = argparse.ArgumentParser()
parser.add_argument('--testno', type=int, default=-10)
parser.add_argument('--subject', type=int, default=0)
parser.add_argument('--seed', type=int, default=42)
parser.add_argument('--gpu_num', type=str, default='0')
parser.add_argument('--config_name', type=str, default='2a')
args = parser.parse_args()

# Config setting
with open(f'./configs/{args.config_name}.yaml') as file:
    config = yaml.load(file, Loader=yaml.FullLoader)
    config = EasyDict(config)

#### Set SEED ####
seed_everything(args.seed)

#### Set Device ####
config['device'] = get_device(args.gpu_num)
cudnn.benchmark = True
cudnn.fastest = True
cudnn.deterministic = True
torch.set_float32_matmul_precision('high')

#### Set Log ####
config['LOG_NAME'] = f'test{args.testno}'

#### Update configs ####
config.lr = float(config.lr)

#### Training ####
config['target_subject'] = args.subject
dataset = get_dataset(args.config_name, config)
kfold = KFold(n_splits=config.k_folds, shuffle=True, random_state=args.seed)

for fold, (train_idx, val_idx) in enumerate(kfold.split(dataset)):
    ### Set dataloader ###
    train_subsampler = torch.utils.data.SubsetRandomSampler(train_idx)
    val_subsampler = torch.utils.data.SubsetRandomSampler(val_idx)

    train_dataloader = DataLoader(dataset,
                                  batch_size=config.batch_size,
                                  pin_memory=False,
                                  num_workers=config.num_workers,
                                  sampler=train_subsampler)
    val_dataloader = DataLoader(dataset,
                                batch_size=config.batch_size,
                                pin_memory=False,
                                num_workers=config.num_workers,
                                sampler=val_subsampler)

    model = get_litmodel(config)
    logger = TensorBoardLogger(config.LOG_PATH,
                               name=f'test{args.testno}/S{config.target_subject:02d}_fold{fold + 1}')
    callbacks = get_callbacks(fold=fold, monitor='val_acc', args=config)

    trainer = Trainer(enable_progress_bar=True,
                      max_epochs=config.EPOCHS,
                      gpus=[int(args.gpu_num)],
                      callbacks=callbacks,
                      default_root_dir=config.CKPT_PATH,
                      logger=logger,
                      )

    trainer.fit(model,
                train_dataloaders=train_dataloader,
                val_dataloaders=val_dataloader)
