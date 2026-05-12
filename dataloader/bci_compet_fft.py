import numpy as np
import torch
from torch.utils.data import Dataset
from os.path import join


class BCIIV2A(torch.utils.data.Dataset):
    def __init__(self, args):
        # self.args = args
        data_path = join(args.BASE_PATH, f'A0{args.target_subject + 1}{"E" if args.is_test else "T"}')
        print(f'Filepath {data_path}')

        data_real = np.load(data_path + '_real.npy')
        data_imag = np.load(data_path + '_imag.npy')
        label = np.load(data_path + '_label.npy')
        if False and not args.is_test:
            mixup_rate = 0.3
            label_groups = []
            for i in range(args.num_classes):
                label_groups.append(np.where(label == i)[0])
            aug_real = []
            aug_imag = []
            for _ in range(1):
                for i in range(len(label)):
                    positive_index = np.random.choice(label_groups[label[i]])
                    if i % 2:
                        aug_real.append(data_real[i])
                        aug_imag.append(data_imag[i] * (1-mixup_rate) + data_imag[positive_index] * mixup_rate)
                    else:
                        aug_real.append(data_real[i] * (1-mixup_rate) + data_real[positive_index] * mixup_rate)
                        aug_imag.append(data_imag[i])
            self.data_real = np.concatenate((data_real, aug_real), axis=0)
            self.data_imag = np.concatenate((data_imag, aug_imag), axis=0)
            self.label = np.concatenate((label,) * 2, axis=0)
        else:
            self.data_real = data_real
            self.data_imag = data_imag
            self.label = label

    def __len__(self):
        return len(self.label)

    def __getitem__(self, idx):
        return {'data_real': self.data_real[idx, ...],
                'data_imag': self.data_imag[idx, ...],
                'label': self.label[idx]}


class BCIIV2B(torch.utils.data.Dataset):
    def __init__(self, args):
        # self.args = args
        # tail = ['04E', '05E'] if args.is_test else ['01T', '02T', '03T']
        tail = ['02T', '03T', '04E', '05E'] if args.is_test else ['01T']
        data_path = [join(args.BASE_PATH, f'B0{args.target_subject + 1}{x}') for x in tail]
        print(f'Filepath {data_path}')

        data_real = []
        data_imag = []
        label = []

        for path in data_path:
            data_real.append(np.load(path + '_real.npy'))
            data_imag.append(np.load(path + '_imag.npy'))
            label.append(np.load(path + '_label.npy'))
        data_real = np.concatenate(data_real, axis=0)
        data_imag = np.concatenate(data_imag, axis=0)
        label = np.concatenate(label, axis=0)

        if True and not args.is_test:
            mixup_rate = 0.3
            label_groups = []
            for i in range(args.num_classes):
                label_groups.append(np.where(label == i)[0])
            aug_real = []
            aug_imag = []
            for _ in range(1):
                for i in range(len(label)):
                    positive_index = np.random.choice(label_groups[label[i]])
                    if i % 2:
                        aug_real.append(data_real[i])
                        aug_imag.append(data_imag[i] * (1-mixup_rate) + data_imag[positive_index] * mixup_rate)
                    else:
                        aug_real.append(data_real[i] * (1-mixup_rate) + data_real[positive_index] * mixup_rate)
                        aug_imag.append(data_imag[i])
            self.data_real = np.concatenate((data_real, aug_real), axis=0)
            self.data_imag = np.concatenate((data_imag, aug_imag), axis=0)
            self.label = np.concatenate((label,) * 2, axis=0)
        else:
            self.data_real = data_real
            self.data_imag = data_imag
            self.label = label

    def __len__(self):
        return len(self.label)

    def __getitem__(self, idx):
        return {'data_real': self.data_real[idx, ...],
                'data_imag': self.data_imag[idx, ...],
                'label': self.label[idx]}

class BCI3_4A(torch.utils.data.Dataset):
    def __init__(self, args):
        # self.args = args
        data_path = join(args.BASE_PATH, f'0{args.target_subject + 1}{"E" if args.is_test else "T"}')
        print(f'Filepath {data_path}')

        data_real = np.load(data_path + '_real.npy')
        data_imag = np.load(data_path + '_imag.npy')
        label = np.load(data_path + '_label.npy')
        if True and not args.is_test:
            mixup_rate = 0.7
            label_groups = []
            for i in range(args.num_classes):
                label_groups.append(np.where(label == i)[0])
            aug_real = []
            aug_imag = []
            for _ in range(1):
                for i in range(len(label)):
                    positive_index = np.random.choice(label_groups[label[i]])
                    if i % 2:
                        aug_real.append(data_real[i])
                        aug_imag.append(data_imag[i] * (1 - mixup_rate) + data_imag[positive_index] * mixup_rate)
                    else:
                        aug_real.append(data_real[i] * (1 - mixup_rate) + data_real[positive_index] * mixup_rate)
                        aug_imag.append(data_imag[i])
            self.data_real = np.concatenate((data_real, aug_real), axis=0)
            self.data_imag = np.concatenate((data_imag, aug_imag), axis=0)
            self.label = np.concatenate((label,) * 2, axis=0)
        else:
            self.data_real = data_real
            self.data_imag = data_imag
            self.label = label

    def __len__(self):
        return len(self.label)

    def __getitem__(self, idx):
        return {'data_real': self.data_real[idx, ...],
                'data_imag': self.data_imag[idx, ...],
                'label': self.label[idx]}


class OpenBMI(torch.utils.data.Dataset):
    def __init__(self, args):
        data_path = join(args.BASE_PATH, f'{(args.target_subject+1):02}{"E" if args.is_test else "T"}')
        print(f'Filepath {data_path}')

        data_real = np.load(data_path + '_real.npy')
        data_imag = np.load(data_path + '_imag.npy')
        label = np.load(data_path + '_label.npy')
        if True and not args.is_test:
            mixup_rate = 0.3
            label_groups = []
            for i in range(args.num_classes):
                label_groups.append(np.where(label == i)[0])
            aug_real = []
            aug_imag = []
            for _ in range(1):
                for i in range(len(label)):
                    positive_index = np.random.choice(label_groups[label[i]])
                    if i % 2:
                        aug_real.append(data_real[i])
                        aug_imag.append(data_imag[i] * (1 - mixup_rate) + data_imag[positive_index] * mixup_rate)
                    else:
                        aug_real.append(data_real[i] * (1 - mixup_rate) + data_real[positive_index] * mixup_rate)
                        aug_imag.append(data_imag[i])
            self.data_real = np.concatenate((data_real, aug_real), axis=0)
            self.data_imag = np.concatenate((data_imag, aug_imag), axis=0)
            self.label = np.concatenate((label,) * 2, axis=0)
        else:
            self.data_real = data_real
            self.data_imag = data_imag
            self.label = label

    def __len__(self):
        return len(self.label)

    def __getitem__(self, idx):
        return {'data_real': self.data_real[idx, ...],
                'data_imag': self.data_imag[idx, ...],
                'label': self.label[idx]}


def get_dataset(config_name, args):
    if '2a' in config_name:
        dataset = BCIIV2A(args)
    elif '2b' in config_name:
        dataset = BCIIV2B(args)
    elif '4a' in config_name:
        dataset = BCI3_4A(args)
    elif 'openbmi' in config_name:
        dataset = OpenBMI(args)
    else:
        raise FileNotFoundError('Wrong dataset.')

    return dataset
