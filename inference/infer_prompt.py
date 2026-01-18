import numpy as np
import torch

def generate_tensors(
    pipeline,
    prompts,
    total_sample_num,
    num_chs,
    space_size,
    time_size,
    g,
    batch_size=128,
):
    c_list = []
    for prompt in prompts:
        prompt = str(prompt)
        c = pipeline.text_encoder.tokenize_and_push_to_device(prompt)
        c_list.append(c)
    c_list = torch.cat(c_list)

    batch_samples = [batch_size] * int(np.floor(total_sample_num / batch_size))
    if total_sample_num % batch_size > 0:
        batch_samples.append(total_sample_num % batch_size)
    if len(batch_samples) == 0:
        batch_samples.append(total_sample_num)

    out_tensor_list = []
    start = 0

    for i, batch_sample in enumerate(batch_samples):
        print(f"[INFO]: (generate_tensors) inference batch {i}")
        
        c_batch = c_list[start : start + batch_sample]
        latents = torch.randn(
            (batch_sample, num_chs, space_size, time_size)
        )
        print('batch_sample:', batch_sample)
        print('c_batch shape:', c_batch.shape)
        out_tensor = pipeline(latents=latents, c=c_batch, g=g, enable_guidance=True)
        out_tensor_list.append(out_tensor)
        start = start + batch_sample

    out_tensor = torch.cat(out_tensor_list)
  

    print(f"[INFO]: (generate_tensors) Generated {out_tensor.shape} tensors")

    return out_tensor
