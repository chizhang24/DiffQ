import subprocess

from utils.util import get_data_files, get_train_valid_pairs

import os 



# quantum pulse experiment
# you can fill in other data files if needed
# data files are stored in ./data folder
#  data/heisenberg_xyz = 1D_XYZ in Table 2 of the paper
#  data/fh = 1D_FH in Table 2 of the paper
#  data/ti = 2D_TFI in Table 2 of the paper
#  data/quantum_pulse = Q_Pulse in Table 2 of the paper
#  data/random_vqe = Random_VQE in Table 2 of the paper

train_files = ['./data/quantum_pulse/quantum_pulse_data_train.h5']
valid_files = ['./data/quantum_pulse/quantum_pulse_data_valid.h5']

store_dirs = ['saves/quantum_pulse_experiment']


for train_file, valid_file, store_dir in zip(train_files, valid_files, store_dirs):
    train_cmd = f'python quantum_pulse_train.py --store_dir {store_dir} --file {train_file} --batch_size 512 --epoch 500' # you can fill in the corresponding training and inference scripts in ./ 
    subprocess.run(train_cmd, shell=True)
    print('finished training')

    infer_cmd = f'python quantum_pulse_infer.py --store_dir {store_dir} --file {valid_file}'
    subprocess.run(infer_cmd, shell=True)
    print('finished inference')
