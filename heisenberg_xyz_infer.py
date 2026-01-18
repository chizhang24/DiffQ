#!/usr/bin/env python
# coding: utf-8

# In[ ]:


from dataset.quantum_dataset import heisenberg_xyz_prompt_dataset
from models.unet import UNet
from pipeline.diffusion_pipeline import DiffusionPipeline
import inference.infer_prompt as infer_prompt
import torch
import torch.nn as nn

import argparse



def main(store_dir, file):

   

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    pipeline = DiffusionPipeline.from_config_file(store_dir, device)

    print("start inference!!!")
    qpd = heisenberg_xyz_prompt_dataset(file)
    num_chs, space_size, time_size = qpd.get_infer_tensor_shape() 
    print(f"num_chs: {num_chs}, space_size: {space_size}, time_size: {time_size}")
    out_tensor = infer_prompt.generate_tensors(
        pipeline,
        qpd.get_prompt_list(),
        len(qpd.get_prompt_list()),
        num_chs, 
        space_size,
        time_size,
        7.5,
        512
    )
    print(f"out_tensor shape: {out_tensor.shape}")
    out_tensor = out_tensor.cpu().numpy()
    qpd.store_inference_result(out_tensor)


if __name__ == "__main__":

    parser = argparse.ArgumentParser(description="Process a file with a given store directory.")
    parser.add_argument("--store_dir", type=str, required=True, help="Directory to store diffusion model files")
    parser.add_argument("--file", type=str, required=True, help="Valid file to process")
    
    args = parser.parse_args()
    main(args.store_dir, args.file)

