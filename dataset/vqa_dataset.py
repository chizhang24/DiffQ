from utils.config_loader import *
from utils.util import DataLoaders
import torch
from torch.utils.data import DataLoader, TensorDataset
from dataset.config_dataset import Config_Dataset
import logging
import dataclasses
from dataclasses import dataclass



@dataclass
class VQA_Config_Dataset_config:
    store_dict: dict
    dataset_to_gpu: bool
    num_s: int
    num_t: int


class VQA_Config_Dataset(Config_Dataset):
    req_params = [f.name for f in dataclasses.fields(VQA_Config_Dataset_config)]

    def __init__(self, device: torch.device = torch.device("cpu"), **parameters):
        logging.info("Initializing VQA_Config_Dataset")
        super().__init__(device, **parameters)

    @property
    def params_config(self):
        params_config = super().params_config
        params_config = VQA_Config_Dataset_config(**params_config)
        return params_config

    def shuffle_tensor_dataset(self, x, y=None, *z):
        rand_indx = torch.randperm(x.shape[0])
        if y is not None:
            assert x.shape[0] == y.shape[0]
            for iz in z:
                assert x.shape[0] == iz.shape[0]
            return x[rand_indx], y[rand_indx], *(iz[rand_indx] for iz in z)
        return x[rand_indx]

    def x_y_preprocess(self, shuffle=False):
        logging.info("Calling x_y_preprocess")

        z_proc = []
        for k, v in self.store_dict.items():
            if k != "x" and k != "y":
                z_proc.append(getattr(self, k))

        x_proc, y_proc = self.x, self.y

        if shuffle:
            x_proc, y_proc, *z_proc = self.shuffle_tensor_dataset(
                x_proc, y_proc, *z_proc
            )

        return x_proc, y_proc, *z_proc

    def valid_split(self, x, y, *z, p_valid=0.1):
        splits = max(int(x.shape[0] * p_valid), 1)
        x, x_valid = x[splits:].clone(), x[:splits].clone()

        t = self.store_dict["y"]
        if t == "tensor":
            y, y_valid = y[splits:].clone(), y[:splits].clone()
        elif t == "numpy":
            y, y_valid = y[splits:], y[:splits]

        else:
            raise NotImplementedError("Not implemented")

        try:
            z = list(iz[splits:].clone() for iz in z)
            z_valid = list(iz[:splits].clone() for iz in z)
        except:
            z = list(iz[splits:] for iz in z)
            z_valid = list(iz[:splits] for iz in z)

        return x, x_valid, y, y_valid, (z, z_valid)

    def get_dataloaders(
        self,
        batch_size,
        p_valid=0.1,
        y_on_cpu=False,
    ):
        logging.info("calling get_dataloaders")
        excepts = []
        if y_on_cpu:
            excepts.append("y")
        if self.params_config.dataset_to_gpu:
            self.to("cuda", excepts=excepts)

        x_proc, y_proc, *z_proc = self.x_y_preprocess()
        x, x_valid, y, y_valid, (z, z_valid) = self.valid_split(
            x_proc, y_proc, *z_proc, p_valid=p_valid
        )

        ds = TensorDataset(x, y, *z)
        ds_valid = TensorDataset(x_valid, y_valid, *z_valid)

        if self.params_config.dataset_to_gpu:
            train_loader = DataLoader(dataset=ds, batch_size=batch_size, shuffle=True)
            valid_loader = DataLoader(
                dataset=ds_valid, batch_size=batch_size, shuffle=True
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
    



