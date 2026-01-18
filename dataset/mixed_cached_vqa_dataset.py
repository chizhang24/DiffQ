from utils.config_loader import *
from utils.util import DataLoaders
import torch
from torch.utils.data import DataLoader, TensorDataset

from dataset.vqa_dataset import VQA_Config_Dataset_config, VQA_Config_Dataset
from dataset.cached_openclip_dataset import Cached_OpenClip_Dataset
import dataclasses
from dataclasses import dataclass

@dataclass
class Mixed_Cached_OpenClip_Dataset_config(VQA_Config_Dataset_config):
    pad_constant: int


class Mixed_Cached_OpenClip_Dataset(Cached_OpenClip_Dataset):
    req_params = [
        f.name for f in dataclasses.fields(Mixed_Cached_OpenClip_Dataset_config)
    ]

    @property
    def params_config(self):
        params_config = {}
        for p in self.req_params:
            params_config[p] = getattr(self, p)
            
        params_config = Mixed_Cached_OpenClip_Dataset_config(**params_config)
        return params_config
    
    def shuffle_tensor_dataset(self, x, y=None, *z):
        rand_indx = torch.randperm(x.shape[0])
        if y is not None:
            assert x.shape[0] == y.shape[0]
            for iz in z:
                assert x.shape[0] == iz.shape[0]
            return x[rand_indx], y[rand_indx], *(iz[rand_indx] for iz in z)
        return x[rand_indx]

    def get_dataloaders(self, batch_size, text_encoder, p_valid=0.1, y_on_cpu=False):
        self.text_encoder = text_encoder

        excepts = []
        if y_on_cpu:
            excepts.append("y")
        if self.params_config.dataset_to_gpu:
            self.to("cuda", excepts=excepts)

        x_proc, y_proc, *z_proc = VQA_Config_Dataset.x_y_preprocess(
            self, shuffle=False
        )  # ... z_proc is `'z' and all other 'c'

        y_proc = self.caching(y_proc, y_on_cpu=y_on_cpu)
        
        x_proc, y_proc, *z_proc = self.shuffle_tensor_dataset(
            x_proc, y_proc, *z_proc
        )  # only possible after str y is cached as tensor
        x, x_valid, y, y_valid, (z, z_valid) = self.valid_split(
            x_proc, y_proc, *z_proc, p_valid=p_valid
        )

        ds = TensorDataset(x, y, *z)
        ds_valid = TensorDataset(x_valid, y_valid, *z_valid)


        if self.params_config.dataset_to_gpu:
            train_loader = DataLoader(
                dataset=ds, batch_size=batch_size, shuffle=True,
            )
            valid_loader = DataLoader(
                dataset=ds_valid,
                batch_size=batch_size,
                shuffle=True,
            )

        else:
            train_loader = DataLoader(
                dataset=ds,
                batch_size=batch_size,
                shuffle=True,
                pin_memory=True,
                num_workers=12,
            )
            valid_loader = DataLoader(
                dataset=ds_valid,
                batch_size=batch_size,
                shuffle=True,
                pin_memory=True,
                num_workers=12,
            )

        self.dataloaders = DataLoaders(train_loader, valid_loader)
        return self.dataloaders