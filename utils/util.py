import gc, sys, traceback
import functools
from typing import Callable
import torch
from torch.utils.data import DataLoader
import torch.nn as nn
import random 
import h5py
import os 





class MemoryCleaner:
    """CLass with static methods to clean (gpu) memory."""
    @staticmethod
    def _clean_tb():
        if hasattr(sys, "last_traceback"):
            traceback.clear_frames(sys.last_traceback)
            delattr(sys, "last_traceback")
        if hasattr(sys, "last_type"):
            delattr(sys, "last_type")
        if hasattr(sys, "last_value"):
            delattr(sys, "last_value")

    @staticmethod
    def purge_mem():
        """Clear all. Purge all memory."""
        MemoryCleaner._clean_tb()
        gc.collect()
        torch.cuda.empty_cache()


def virtual(f: callable) -> callable:
    """Decorator to enfore subclass method implementations and raises error at method calls."""

    @functools.wraps(f)
    def inner(self, *args, **kwargs):
        raise NotImplementedError(
            f"Virtual method {f.__name__} needs to be implemented by subclass {self.__class__.__name__}."
        )

    return inner


class DataLoaders:
    """Combines train and valid `DataLoader`."""

    def __init__(self, *dls: list[DataLoader]):
        self.train, self.valid = dls[:2]


def infer_torch_device():
    if torch.cuda.is_available():
        torch.backends.cudnn.benchmark = True

        dev_cap = torch.cuda.get_device_capability()

        if dev_cap[0] >= 8:  # AMPERE
            print(
                f"[INFO]: Cuda device has a capability of {dev_cap[0]}.{dev_cap[1]} (>= 8), allowing tf32 matmul."
            )
            torch.backends.cuda.matmul.allow_tf32 = True

        return torch.device("cuda")
    return torch.device("cpu")


def number_of_paramters(model: nn.Module):
    return sum([p.flatten().shape[0] for p in model.parameters()])


def normalize_tensor(t: torch.Tensor):
    """[0,1] to [-1,1]"""
    return t * 2.0 - 1.0


def scale_tensor(t: torch.Tensor):
    """[-1,1] to [0,1]"""
    return (t / 2.0 + 0.5).clamp(0.0, 1.0)



# Split the data into training and validation sets 
def split_data(data_file, split_ratio=0.7):
    temp_data_file_name = data_file.split('.')[0]

    train_data_file = temp_data_file_name + '_train.h5'
    valid_data_file = temp_data_file_name + '_valid.h5'


    random.seed(42)


    with h5py.File(data_file, 'r') as f_in:
        group_names = list(f_in.keys())
        first_group_name = group_names[0]
        keys = list(f_in[first_group_name].keys())
        
        random.shuffle(keys)
        
        total_num_samples = len(keys)

        train_count = int(total_num_samples * split_ratio)


        train_keys = set(random.sample(keys, train_count))
        valid_keys = set(keys) - train_keys
        with h5py.File(train_data_file, 'w') as f_train, h5py.File(valid_data_file, 'w') as f_valid:
            for group_name in f_in.keys():
                train_group = f_train.create_group(group_name)
                valid_group = f_valid.create_group(group_name)

                for key in keys:
                    data = f_in[group_name][key][...]
                    if key in train_keys:
                        train_group.create_dataset(key, data=data)
                    elif key in valid_keys:
                        valid_group.create_dataset(key, data=data)


    return train_data_file, valid_data_file


# rename data groups in h5 file
def rename_group(h5_file, old_group_name, new_group_name):
    with h5py.File(h5_file, "r+") as f:
        if old_group_name in f:
            # Create a new group with the new name
            f.copy(old_group_name, new_group_name)
            # Delete the old group
            del f[old_group_name]
            print(f"Renamed '{old_group_name}' → '{new_group_name}'")
        else:
            print(f"Group '{old_group_name}' not found!")

#list all h5 files in a folder
def get_data_files(folder_path):
    
    h5_files=[]

    for root, _, files in os.walk(folder_path):
        for file in files:
            if file.endswith(".h5"):
                h5_files.append(os.path.join(root, file))


    return h5_files 

#list all group names in an h5 file
def get_group_names(h5_file):
    with h5py.File(h5_file, "r") as f:
        group_names = list(f.keys())
    return group_names



def create_subdirs(root_dir, subdirs):
    for subdir in subdirs:
        path = os.path.join(root_dir, subdir)
        os.makedirs(path, exist_ok=True)

    print("All required subdirectories created successfully.")


def get_train_valid_pairs(data_files):

    # Dictionary to store matched training & validation files
    experiment_files = {}

    # Process files and group them by experiment name
    for file in data_files:
        base_name = os.path.basename(file)  # Get filename without path
        experiment_name = base_name.replace("_train.h5", "").replace("_valid.h5", "")  # Remove train/valid
        if experiment_name not in experiment_files:
            experiment_files[experiment_name] = {"train": None, "valid": None}

        # Assign train/valid files to their respective keys
        if "train.h5" in base_name:
            experiment_files[experiment_name]["train"] = file
        elif "valid.h5" in base_name:
            experiment_files[experiment_name]["valid"] = file

        if 'vqe' in experiment_name:
            store_dir = 'saves/vqe/' + experiment_name + '/'
            experiment_files[experiment_name]['store_dir'] = store_dir
        if 'qaoa' in experiment_name:
            store_dir = 'saves/qaoa/' + experiment_name + '/'
            experiment_files[experiment_name]['store_dir'] = store_dir

        if 'quantum_pulse' in experiment_name:
            store_dir = 'saves/quantum_pulse/' + experiment_name + '/'
            experiment_files[experiment_name]['store_dir'] = store_dir

        if 'heisenberg_xyz' in experiment_name:
            store_dir = 'saves/heisenberg_xyz/' + experiment_name + '/'
            experiment_files[experiment_name]['store_dir'] = store_dir
       
        if 'nh3' in experiment_name:
            store_dir = 'saves/molecule/' + experiment_name + '/'
            experiment_files[experiment_name]['store_dir'] = store_dir
    # Separate into lists while keeping matched files at the same index
    train_files = []
    valid_files = []
    store_dirs = []
    for experiment, files in experiment_files.items():
        if files["train"] and files["valid"]:  # Only include fully matched pairs
            train_files.append(files["train"])
            valid_files.append(files["valid"])
            store_dirs.append(files['store_dir'])
    assert (len(train_files) == len(valid_files)  and len(valid_files) == len(store_dirs)), "Mismatch in number of train and valid files"

    return train_files, valid_files, store_dirs
