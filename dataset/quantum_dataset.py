import h5py
import torch
from dataset.vqa_dataset import VQA_Config_Dataset
import numpy as np
from dataset.mixed_cached_vqa_dataset import Mixed_Cached_OpenClip_Dataset

from models.frozen_open_clip import CachedFrozenOpenCLIPEmbedder




def retrieve_vqe_data(file_path):
    data_block = []
    hamil_string = []
    n_qubits = []
    with h5py.File(file_path, 'r') as f:
        for group_name, group in f.items(): 
            if isinstance(group, h5py.Group):
                if group_name == 'model_param':
                    for key, dataset in group.items():
                        if isinstance(dataset, h5py.Dataset):
                            data_block.append(dataset[...])

                if group_name == 'hamil_string':
                    for key, dataset in group.items():
                        if isinstance(dataset, h5py.Dataset):
                            hamil_string.append(dataset[...])


                if group_name == 'num_qubit':
                    for key, dataset in group.items():
                        if isinstance(dataset, h5py.Dataset):
                            n_qubits.append(dataset[...])
        f.close()

        temp = [torch.Tensor(data_item) for data_item in data_block]
        model_param = torch.stack(temp)

        hamil_string_n = np.array(
            ['VQE Hamiltonian' + string_object.item().decode("utf-8") for string_object in hamil_string]
        )


        params = {}
        params["store_dict"] = {"x": "tensor", "y": "numpy"}
        

        params["num_chs"], params["num_s"], params["num_t"] = model_param[0].shape 


        return model_param, hamil_string_n, params, n_qubits 


def retrieve_qaoa_data(file_path):
    num_graph_nodes = []
    data_block = []
    graphs = []

    with h5py.File(file_path, "r") as f:
        for group_name, group in f.items():
            if isinstance(group, h5py.Group):
                if group_name == "model_param":
                    for key, dataset in group.items():
                        if isinstance(dataset, h5py.Dataset):
                            data = dataset[...]
                            if data.ndim == 3:
                                data_block.append(dataset[...])
                            elif data.ndim == 2:
                                data = np.expand_dims(data, axis=0)
                                data_block.append(data)


                if group_name == "graph":
                    for key, dataset in group.items():
                        if isinstance(dataset, h5py.Dataset):
                            graphs.append(dataset[...])

                if group_name == "n_qubits":
                    for key, dataset in group.items():
                        if isinstance(dataset, h5py.Dataset):
                            num_graph_nodes.append(dataset[...])
        f.close()

        temp = [torch.Tensor(data_item) for data_item in data_block]
        model_param = torch.stack(temp)
        graph_n = np.array(
            [string_object.item().decode("utf-8") for string_object in graphs]
        )

        params = {}
        params["store_dict"] = {"x": "tensor", "y": "numpy"}



        params["num_chs"], params["num_s"], params["num_t"] = model_param[0].shape
       

        return model_param, graph_n, params, num_graph_nodes

def retrieve_quantum_pulse_data(file_path):
    data_block = []
    prompt = []

    n_qubits = []

    with h5py.File(file_path, "r") as f:

        for group_name, group in f.items():
            if isinstance(group, h5py.Group):
                if group_name == "model_param":
                    for key, dataset in group.items():
                        if isinstance(dataset, h5py.Dataset):
                            data_block.append(dataset[...])

                if group_name == "prompt":
                    for key, dataset in group.items():
                        if isinstance(dataset, h5py.Dataset):
                            prompt.append(dataset[...])

                if group_name == "n_qubits":
                    for key, dataset in group.items():
                        if isinstance(dataset, h5py.Dataset):
                            n_qubits.append(dataset[...])
        f.close()

        temp = [torch.Tensor(data_item) for data_item in data_block]
        model_param = torch.stack(temp)

        prompt_n = np.array(
            [string_object.item().decode("utf-8") for string_object in prompt]
        )


        params = {}
        params["store_dict"] = {"x": "tensor", "y": "numpy"}
        

        params["num_chs"], params["num_s"], params["num_t"] = model_param[0].shape 


        return model_param, prompt_n, params, n_qubits



def retrieve_heisenberg_xyz_data(file_path):
    data_block = []
    coupling_const = []

    n_qubits = []

    with h5py.File(file_path, "r") as f:

        for group_name, group in f.items():
            if isinstance(group, h5py.Group):
                if group_name == "model_param":
                    for key, dataset in group.items():
                        if isinstance(dataset, h5py.Dataset):
                            data_block.append(dataset[...])

                if group_name == "coupling_const":
                    for key, dataset in group.items():
                        if isinstance(dataset, h5py.Dataset):
                            coupling_const.append(dataset[...])

                if group_name == "n_qubits":
                    for key, dataset in group.items():
                        if isinstance(dataset, h5py.Dataset):
                            n_qubits.append(dataset[...])
        f.close()

        temp = [torch.Tensor(data_item) for data_item in data_block]
        model_param = torch.stack(temp)

        coupling_const_n = []

        for c_const in coupling_const:
            c_const = np.round(c_const, 2)
            prompt = f"coupling constants: {c_const}"
            coupling_const_n.append(prompt)
        coupling_const_n = np.array(coupling_const_n)

        params = {}
        params["store_dict"] = {"x": "tensor", "y": "numpy"}
        

        params["num_chs"], params["num_s"], params["num_t"] = model_param[0].shape 


        return model_param, coupling_const_n, params, n_qubits




def retrieve_nh3_data(file_path):

    data_block = []
    coordinate = []

    n_qubits = []

    with h5py.File(file_path, "r") as f:

        for group_name, group in f.items():
            if isinstance(group, h5py.Group):
                if group_name == "model_param":
                    for key, dataset in group.items():
                        if isinstance(dataset, h5py.Dataset):
                            data_block.append(dataset[...])

                if group_name == "coordinate":
                    for key, dataset in group.items():
                        if isinstance(dataset, h5py.Dataset):
                            coordinate.append(dataset[...])

                if group_name == "n_qubits":
                    for key, dataset in group.items():
                        if isinstance(dataset, h5py.Dataset):
                            n_qubits.append(dataset[...])
        f.close()

    temp = [torch.Tensor(data_item) for data_item in data_block]
    model_param = torch.stack(temp)

    coordinate_n = []

    for coord in coordinate:
        coord = np.round(coord, 3)
        prompt = f"NH3 molecule coordinate: {coord.tolist()}"
        coordinate_n.append(prompt)
    coordinate_n = np.array(coordinate_n)
    params = {}
    params["store_dict"] = {"x": "tensor", "y": "numpy"}
    

    params["num_chs"], params["num_s"], params["num_t"] = model_param[0].shape 

    return model_param, coordinate_n, params, n_qubits




def retrieve_hehp_data(file_path):
    data_block = []
    n_qubits = []

    coordinate = []

    with h5py.File(file_path, "r") as f:

        for group_name, group in f.items():
            if isinstance(group, h5py.Group):
                if group_name == "model_param":
                    for key, dataset in group.items():
                        if isinstance(dataset, h5py.Dataset):
                            data_block.append(dataset[...])

                if group_name == "bond_length":
                    for key, dataset in group.items():
                        if isinstance(dataset, h5py.Dataset):
                            bond_length = dataset[...].item()
                            coord  = np.array([[bond_length / 3, 0.0, 0.0], [-2 * bond_length / 3, 0.0, 0.0]])
                            coordinate.append(coord)


                if group_name == "n_qubits":
                    for key, dataset in group.items():
                        if isinstance(dataset, h5py.Dataset):
                            n_qubits.append(dataset[...])
        f.close()

    temp = [torch.Tensor(data_item) for data_item in data_block]
    model_param = torch.stack(temp)

    coordinate_n = []

    for coord in coordinate:
        coord = np.round(coord, 3)
        prompt = f"HeH+ {coord.tolist()}"
        coordinate_n.append(prompt)
    coordinate_n = np.array(coordinate_n)
    params = {}
    params["store_dict"] = {"x": "tensor", "y": "numpy"}


    params["num_chs"], params["num_s"], params["num_t"] = model_param[0].shape 

    return model_param, coordinate_n, params, n_qubits









def retrieve_h2_data(file_path):
    data_block = []
    n_qubits = []

    coordinate = []

    with h5py.File(file_path, "r") as f:

        for group_name, group in f.items():
            if isinstance(group, h5py.Group):
                if group_name == "model_param":
                    for key, dataset in group.items():
                        if isinstance(dataset, h5py.Dataset):
                            data_block.append(dataset[...])

                if group_name == "bond_length":
                    for key, dataset in group.items():
                        if isinstance(dataset, h5py.Dataset):
                            bond_length = dataset[...].item()
                            coord  = np.array([[-bond_length / 2, 0.0, 0.0],[bond_length / 2, 0.0, 0.0]   ])
                            coordinate.append(coord)


                if group_name == "n_qubits":
                    for key, dataset in group.items():
                        if isinstance(dataset, h5py.Dataset):
                            n_qubits.append(dataset[...])
        f.close()

    temp = [torch.Tensor(data_item) for data_item in data_block]
    model_param = torch.stack(temp)

    coordinate_n = []

    for coord in coordinate:

        prompt = f"The coordinate of the H2 molecule is:  {coord.tolist()}, the shape of the parameter tensor is: {model_param[0].shape}, the number of qubits is: {n_qubits[0]}"
        coordinate_n.append(prompt)
    coordinate_n = np.array(coordinate_n)
    params = {}
    params["store_dict"] = {"x": "tensor", "y": "numpy"}


    params["num_chs"], params["num_s"], params["num_t"] = model_param[0].shape 

    return model_param, coordinate_n, params, n_qubits







def retrieve_fermi_hubbard_data(file_path):
    data_block = []
    t_U = []

    n_qubits = []

    with h5py.File(file_path, "r") as f:

        for group_name, group in f.items():
            if isinstance(group, h5py.Group):
                if group_name == "model_param":
                    for key, dataset in group.items():
                        if isinstance(dataset, h5py.Dataset):
                            data_block.append(dataset[...])

                if group_name == "t_U":
                    for key, dataset in group.items():
                        if isinstance(dataset, h5py.Dataset):
                            t_U.append(dataset[...])

                if group_name == "n_qubits":
                    for key, dataset in group.items():
                        if isinstance(dataset, h5py.Dataset):
                            n_qubits.append(dataset[...])
        f.close()

        temp = [torch.Tensor(data_item) for data_item in data_block]
        model_param = torch.stack(temp)

        t_U_n = []

        for c_const in t_U:
            t = c_const[0]
            U = c_const[1]
            t = np.round(t, 2)
            U = np.round(U, 2)
            prompt = f"t: {t}, U: {U}"
            t_U_n.append(prompt)
        t_U_n = np.array(t_U_n)
        params = {}
        params["store_dict"] = {"x": "tensor", "y": "numpy"}
        

        params["num_chs"], params["num_s"], params["num_t"] = model_param[0].shape 


        return model_param, t_U_n, params, n_qubits
    



def retrieve_transverse_ising_data(file_path):
    data_block = []
    j_h = []

    n_qubits = []

    with h5py.File(file_path, "r") as f:

        for group_name, group in f.items():
            if isinstance(group, h5py.Group):
                if group_name == "model_param":
                    for key, dataset in group.items():
                        if isinstance(dataset, h5py.Dataset):
                            data_block.append(dataset[...])

                if group_name == "j_h":
                    for key, dataset in group.items():
                        if isinstance(dataset, h5py.Dataset):
                            j_h.append(dataset[...])

                if group_name == "n_qubits":
                    for key, dataset in group.items():
                        if isinstance(dataset, h5py.Dataset):
                            n_qubits.append(dataset[...])
        f.close()

        temp = [torch.Tensor(data_item) for data_item in data_block]
        model_param = torch.stack(temp)

        j_h_n = []

        for c_const in j_h:
            j = c_const[0]
            h = c_const[1]
            j = np.round(j, 2)
            h = np.round(h, 2)
            prompt = f"j: {j}, h: {h}"
            j_h_n.append(prompt)
        j_h_n = np.array(j_h_n)
        params = {}
        params["store_dict"] = {"x": "tensor", "y": "numpy"}
        

        params["num_chs"], params["num_s"], params["num_t"] = model_param[0].shape 


        return model_param, j_h_n, params, n_qubits

class VQADatasetBase:
    """Base class for VQE and QAOA datasets."""

    def __init__(self, file_path, data_retriever_fn, device="cpu", batch_size=128):
        self.file_path = file_path
        self.device = device
        self.batch_size = batch_size
        
        # Load dataset using the provided function
        data_x, data_y, params, num_qubit_info = data_retriever_fn(self.file_path)
        self.num_qubit_info = num_qubit_info

        self.num_chs = params["num_chs"]
        params["dataset_to_gpu"] = device != "cpu"

        # Configure VQA dataset
        self.qdataset = VQA_Config_Dataset(store_device=self.device, **params)
        self.qdataset.x = data_x
        self.qdataset.y = data_y

        # Configure OpenClip dataset
        params["pad_constant"] = 0
        self.clip_dataset = Mixed_Cached_OpenClip_Dataset(device, **params)
        self.clip_dataset.x = data_x
        self.clip_dataset.y = data_y

        # Initialize text encoder
        self.text_encoder = CachedFrozenOpenCLIPEmbedder(arch="ViT-B-32", version="laion2b_s34b_b79k")

        # Configure data loaders
        y_on_cpu = device == "cpu"
        self.data_loaders = self.clip_dataset.get_dataloaders(
            batch_size=self.batch_size,
            text_encoder=self.text_encoder.to(device),
            y_on_cpu=y_on_cpu,
        )

    def get_data_loaders(self):
        return self.data_loaders

    def get_text_encoder(self):
        return self.text_encoder
    
    def get_num_qubit_info(self):
        return self.num_qubit_info
    
    def get_num_chs(self):
        return self.num_chs




class vqe_dataset(VQADatasetBase):
    def __init__(self, file_path, device="cpu", batch_size=128):
        super().__init__(file_path, retrieve_vqe_data, device, batch_size)
    

class qaoa_dataset(VQADatasetBase):
    def __init__(self, file_path, device="cpu", batch_size=128):
        super().__init__(file_path, retrieve_qaoa_data, device, batch_size)


class quantum_pulse_dataset(VQADatasetBase):
    def __init__(self, file_path, device="cpu", batch_size=128):
        super().__init__(file_path, retrieve_quantum_pulse_data, device, batch_size)

class heisenberg_xyz_dataset(VQADatasetBase):
    def __init__(self, file_path, device="cpu", batch_size=128):
        super().__init__(file_path, retrieve_heisenberg_xyz_data, device, batch_size)

class nh3_dataset(VQADatasetBase):
    def __init__(self, file_path, device="cpu", batch_size=128):
        super().__init__(file_path, retrieve_nh3_data, device, batch_size)


class hehp_dataset(VQADatasetBase):
    def __init__(self, file_path, device="cpu", batch_size=128):
        super().__init__(file_path, retrieve_hehp_data, device, batch_size)


class fermi_hubbard_dataset(VQADatasetBase):
    def __init__(self, file_path, device="cpu", batch_size=128):
        super().__init__(file_path, retrieve_fermi_hubbard_data, device, batch_size)



class h2_dataset(VQADatasetBase):
    def __init__(self, file_path, device="cpu", batch_size=128):
        super().__init__(file_path, retrieve_h2_data, device, batch_size)

class transverse_ising_dataset(VQADatasetBase):
    def __init__(self, file_path, device="cpu", batch_size=128):
        super().__init__(file_path, retrieve_transverse_ising_data, device, batch_size)


def get_qaoa_prompt_list(file_path):
    prompt_list = []

    with h5py.File(file_path, "r") as f:
        graphs_group = f["graph"]
        for key in graphs_group.keys():
            prompt = graphs_group[key][()].decode("utf-8")
            prompt_list.append(prompt)
        f.close()
    return prompt_list


def get_vqe_prompt_list(file_path):
    prompt_list = []

    with h5py.File(file_path, "r") as f:
        hamil_group = f["hamil_string"]
        for key in hamil_group.keys():
            prompt = "VQE Hamiltonian" + hamil_group[key][()].decode("utf-8")
            prompt_list.append(prompt)
        f.close()
    return prompt_list


def get_quantum_pulse_prompt_list(file_path):

    prompt_list = []
    
    with h5py.File(file_path, "r") as f:
        prompt_group = f["prompt"]
        for key in prompt_group.keys():
            prompt = prompt_group[key][()].decode("utf-8")
            prompt_list.append(prompt)
        f.close()
    return prompt_list


def get_heisenberg_xyz_prompt_list(file_path):
    prompt_list = []
    
    with h5py.File(file_path, "r") as f:
        coupling_const_group = f["coupling_const"]
        for key in coupling_const_group.keys():
            c_const = np.round(coupling_const_group[key][...], 2)
            prompt  = f"coupling constants: {c_const}"
            prompt_list.append(prompt)
        f.close()
    return prompt_list



def get_fermi_hubbard_prompt_list(file_path):
    prompt_list = []
    
    with h5py.File(file_path, "r") as f:
        t_U_group = f["t_U"]
        for key in t_U_group.keys():
            t = t_U_group[key][...][0]
            U = t_U_group[key][...][1]
            t = np.round(t, 2)
            U = np.round(U, 2)
            prompt = f"t: {t}, U: {U}"
            prompt_list.append(prompt)
        f.close()
    return prompt_list


def get_transverse_ising_prompt_list(file_path):
    prompt_list = []
    
    with h5py.File(file_path, "r") as f:
        j_h_group = f["j_h"]
        for key in j_h_group.keys():
            j = j_h_group[key][...][0]
            h = j_h_group[key][...][1]
            j = np.round(j, 2)
            h = np.round(h, 2)
            prompt = f"t: {j}, U: {h}"
            prompt_list.append(prompt)
        f.close()
    return prompt_list





def get_nh3_prompt_list(file_path):
    prompt_list = []
    
    with h5py.File(file_path, "r") as f:
        coordinate_group = f["coordinate"]
        for key in coordinate_group.keys():
            coord = np.round(coordinate_group[key][...], 3)
            prompt  = f"NH3 molecule coordinate: {coord.tolist()}"
            prompt_list.append(prompt)
        f.close()
    return prompt_list


def get_hehp_prompt_list(file_path):
    prompt_list = []
    
    with h5py.File(file_path, "r") as f:
        bond_length_group = f["bond_length"]
        for key in bond_length_group.keys():
            bond_length = bond_length_group[key][...].item()
            coord  = np.array([[bond_length / 3, 0.0, 0.0], [-2 * bond_length / 3, 0.0, 0.0]])
            prompt  = f"HeH+ molecule coordinate: {coord.tolist()}"
            prompt_list.append(prompt)
        f.close()
    return prompt_list


def get_h2_prompt_list(file_path):
    prompt_list = []
    
    with h5py.File(file_path, "r") as f:
        bond_length_group = f["bond_length"]
        for key in bond_length_group.keys():
            bond_length = bond_length_group[key][...].item()
            coord  = np.array([[-bond_length / 2, 0.0, 0.0],[bond_length / 2, 0.0, 0.0]])
            prompt  =  prompt = f"The coordinate of the H2 molecule is:  {coord.tolist()}, the shape of the parameter tensor is: (3, 2, 4), the number of qubits is: 4"
            prompt_list.append(prompt)
        f.close()
    return prompt_list








class PromptDatasetBase:
    def __init__(self, file_path, prompt_retriever_fn):
        self.file_path = file_path
        self.prompt_list = prompt_retriever_fn(self.file_path)

    def get_prompt_list(self):
        return self.prompt_list
    
    def store_inference_result(self, input_tensor):
        with h5py.File(self.file_path, "a") as f:
            if "diff_model_param" not in f:
                f.create_group("diff_model_param")
            else:
                del f["diff_model_param"]
                f.create_group("diff_model_param")
            
            diff_model_param_group = f["diff_model_param"]
            refer_group = f["loss_history"]
            index = 0
            for key in refer_group.keys():
                diff_model_param = input_tensor[index]
                index = index + 1
                diff_model_param_group.create_dataset(key, data=diff_model_param)
            f.close()

    def get_infer_tensor_shape(self):
        with h5py.File(self.file_path, "r") as f:
            for group_name, group in f.items():
                if isinstance(group, h5py.Group):
                    if group_name == 'model_param':
                        for key, dataset in group.items():
                            if isinstance(dataset, h5py.Dataset):
                                model_param = dataset[...]
                                if model_param.ndim == 2:
                                    model_param = np.expand_dims(model_param, axis=0)
                                return model_param.shape
            f.close() 



class qaoa_prompt_dataset(PromptDatasetBase):
    def __init__(self, file_path):
        super().__init__(file_path, get_qaoa_prompt_list)
     

class vqe_prompt_dataset(PromptDatasetBase):
    def __init__(self, file_path):
        super().__init__(file_path, get_vqe_prompt_list)



class quantum_pulse_prompt_dataset(PromptDatasetBase):
    def __init__(self, file_path):
        super().__init__(file_path, get_quantum_pulse_prompt_list)


class heisenberg_xyz_prompt_dataset(PromptDatasetBase):
    def __init__(self, file_path):
        super().__init__(file_path, get_heisenberg_xyz_prompt_list)


class fermi_hubbard_prompt_dataset(PromptDatasetBase):
    def __init__(self, file_path):
        super().__init__(file_path, get_fermi_hubbard_prompt_list)

class transverse_ising_prompt_dataset(PromptDatasetBase):
    def __init__(self, file_path):
        super().__init__(file_path, get_transverse_ising_prompt_list)


class nh3_prompt_dataset(PromptDatasetBase):
    def __init__(self, file_path):
        super().__init__(file_path, get_nh3_prompt_list)

class hehp_prompt_dataset(PromptDatasetBase):
    def __init__(self, file_path):
        super().__init__(file_path, get_hehp_prompt_list)

class h2_prompt_dataset(PromptDatasetBase):
    def __init__(self, file_path):
        super().__init__(file_path, get_h2_prompt_list)