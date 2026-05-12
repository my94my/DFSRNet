'''Import libraires'''
from datetime import datetime
from glob import glob

import numpy as np
import pandas as pd
import torch
import torch.backends.cudnn as cudnn
import torch.nn.functional as F
import yaml
from easydict import EasyDict
from pytorch_lightning import Trainer, seed_everything
from sklearn.metrics import accuracy_score, cohen_kappa_score
from sklearn.model_selection import KFold
from torch.utils.data import DataLoader

from dataloader.bci_compet_fft import get_dataset
from model.new_litmodel import get_litmodel
from utils.setup_utils import (
    get_device,
)

'''Argparse'''
import argparse

parser = argparse.ArgumentParser()
parser.add_argument('--config_name', type=str, default='2a')
parser.add_argument('--testno', type=str, default='2000')
parser.add_argument('--seed', type=int, default=42)
parser.add_argument('--gpu_num', type=str, default='0')
args = parser.parse_args()

### Set confings
config_name = args.config_name

with open(f'configs/{config_name}.yaml') as file:
    config = yaml.load(file, Loader=yaml.FullLoader)
    config = EasyDict(config)

config['current_time'] = datetime.now().strftime('%Y%m%d')

#### Set Checkpoint ####
config['LOG_NAME'] = f'test{args.testno}'

#### Set Device ####
config['device'] = get_device(args.gpu_num)
cudnn.benchmark = True
cudnn.fastest = True
cudnn.deterministic = True
torch.set_float32_matmul_precision('high')

#### Set SEED ####
seed_everything(args.seed)

### Evaluation
total_results = []
total_kappas = []
preds = []
preds_label = []
labels = []

config.is_test = True
for num_subject in range(9):
    config['target_subject'] = num_subject

    dataset = get_dataset(config_name, config)

    results = np.zeros((dataset.label.shape[0], config.num_classes))

    kfold = KFold(n_splits=config.k_folds, shuffle=True, random_state=args.seed)

    for fold, (train_idx, val_idx) in enumerate(kfold.split(dataset)):
        test_dataloader = DataLoader(dataset,
                                     batch_size=config.batch_size,
                                     pin_memory=False,
                                     num_workers=config.num_workers)

        ckpt_path = sorted(glob(f'{config.CKPT_PATH}/{config.LOG_NAME}/fold_{fold + 1}/*S{num_subject:02d}*'))[-1]
        print(ckpt_path)
        model = get_litmodel(config)
        model.load_state_dict(torch.load(ckpt_path, map_location=config.device)['state_dict'], strict=False)

        trainer = Trainer(
            gpus=[int(args.gpu_num)],
        )

        logits = trainer.predict(model, dataloaders=test_dataloader)
        logits = torch.cat(logits, dim=0)
        result = logits.argmax(axis=1)
        result = F.one_hot(result, num_classes=config.num_classes).detach().cpu().numpy()
        results += result

        torch.cuda.empty_cache()
    results /= 10

    preds.append(results)
    results = results.argmax(axis=1)
    preds_label.append(results)
    total_results.append(accuracy_score(results, dataset.label))
    total_kappas.append(cohen_kappa_score(results, dataset.label))
    labels.append(dataset.label)

### Accuracy
acc_result_df = pd.DataFrame(total_results)
acc_result_df.index = [f'S{idx + 1}' for idx in range(9)]
acc_result_df.loc['Avg.'] = acc_result_df.mean()

### Kappa
kappa_result_df = pd.DataFrame(total_kappas)
kappa_result_df.index = [f'S{idx + 1}' for idx in range(config.num_subjects)]
kappa_result_df.loc['Avg.'] = kappa_result_df.mean()

result_df = pd.merge(acc_result_df, kappa_result_df, left_index=True, right_index=True, how='inner')
result_df.columns = ['Acc.', 'Kappa']

print('\n\n')
print('=' * 24)
print('=' * 7, ' Result ', '=' * 7)
print(result_df)
print('=' * 24)
print('=' * 24)
print('\n\n')
