import torchquantum as tq
from torchquantum.measurement import expval_joint_analytical
from torchquantum.pulse.pulses import QuantumPulseDirect
import numpy as np
import torch
import torch.nn as nn

class MAXCUT(tq.QuantumModule):
    def __init__(self, n_wires, input_graph, n_layers):
        super().__init__()

        self.n_wires = n_wires

        self.input_graph = input_graph  # list of edges
        self.n_layers = n_layers

        self.betas = torch.nn.Parameter(0.01 * torch.rand(self.n_layers))
        self.gammas = torch.nn.Parameter(0.01 * torch.rand(self.n_layers))

    def mixer(self, qdev, beta):
        for wire in range(self.n_wires):
            qdev.rx(
                wires=wire,
                params=beta.unsqueeze(0),
            )  # type: ignore

    def entangler(self, qdev, gamma):
        for edge in self.input_graph:
            qdev.cx(
                [edge[0], edge[1]],
            )  # type: ignore
            qdev.rz(
                wires=edge[1],
                params=gamma.unsqueeze(0),
            )  # type: ignore
            qdev.cx(
                [edge[0], edge[1]],
            )  # type: ignore

    def edge_to_PauliString(self, edge):
        # construct pauli string
        pauli_string = ""
        for wire in range(self.n_wires):
            if wire in edge:
                pauli_string += "Z"
            else:
                pauli_string += "I"
        return pauli_string

    def circuit(self, qdev):
        for wire in range(self.n_wires):
            qdev.h(
                wires=wire,
            )  # type: ignore

        for i in range(self.n_layers):
            self.mixer(qdev, self.betas[i])
            self.entangler(qdev, self.gammas[i])

    def forward(self, measure_all=False):
        qdev = tq.QuantumDevice(
            n_wires=self.n_wires, device=self.betas.device, record_op=False
        )

        self.circuit(qdev)
        if measure_all is False:
            expVal = 0
            for edge in self.input_graph:
                pauli_string = self.edge_to_PauliString(edge)
                expv = expval_joint_analytical(qdev, observable=pauli_string)
                expVal += 0.5 * expv
                # print(pauli_string, expv)
            # print(expVal)
            return expVal
        else:
            return tq.measure(qdev, n_shots=1024, draw_id=0)


def backprop_optimize(model):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = model.to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.01)
    optimizer.zero_grad()
    loss = model()
    loss.backward()
    optimizer.step()
    return loss.item()


class QuantumPulseModel(nn.Module):
    def __init__(self, n_qubits: int, n_steps: int, hamiltonians, device: torch.device):
        super().__init__()
        self.n_qubits = n_qubits
        self.n_steps = n_steps
        self.device = device

        self.hamiltonians = [
            torch.tensor(h, dtype=torch.float32, device=self.device)
            for h in hamiltonians
        ]

        self.single_qubit_pulses = nn.ModuleList(
            [
                QuantumPulseDirect(n_steps=n_steps, hamil=hamil).to(self.device)
                for hamil in self.hamiltonians[:n_qubits]
            ]
        )

        self.multi_qubit_pulses = nn.ModuleList(
            [
                QuantumPulseDirect(n_steps=n_steps, hamil=hamil).to(self.device)
                for hamil in self.hamiltonians[n_qubits:]
            ]
        )

    def forward(self):
        single_unitaries = [pulse.get_unitary() for pulse in self.single_qubit_pulses]

        # Combine single qubit unitaries
        overall_u = single_unitaries[0]
        # print(overall_u)
        for unitary in single_unitaries[1:]:
            overall_u = torch.kron(overall_u, unitary)
            # print(overall_u)
        # Apply multi qubit unitaries

        for pulse in self.multi_qubit_pulses:
            overall_u = overall_u @ pulse.get_unitary()
            # print(overall_u)

        return overall_u

    def to(self, device):

        return super().to(device)

    def get_trainable_parameters(self):
        """
        Returns a list of all trainable parameters in the model.

        Returns:
            List[torch.tensor]: List of trainable parameters in tensor type.
        """
        trainable_parameters = [param.data for param in self.parameters()]
        return trainable_parameters


class VQE:
    def __init__(self, num_qubit, num_coeffs=3):

        self.num_qubit = num_qubit
        self.circuit = None
        self.hamiltonian_info = {"n_wires": num_qubit, "hamil_list": []}
        self.num_coeffs = num_coeffs

    def generate_random_hamiltonian_info(self):
        weights = np.random.randint(10, size=self.num_coeffs)
        for weight in weights:
            pauli_string = ""
            for i in range(self.num_qubit):
                pauli_string += self.z_or_i()
            self.hamiltonian_info["hamil_list"].append(
                {
                    "pauli_string": pauli_string,
                    "coeff": float(weight * 0.5),  # Scale the weight by 0.5
                }
            )

        hamil_info = self.hamiltonian_info
        self.hamil_string = "+".join(
            f"{entry['coeff']}*{entry['pauli_string']}"
            for entry in hamil_info["hamil_list"]
        )

    def z_or_i(self):
        p = 0.5
        if random.random() > p:
            return "Z"
        else:
            return "I"


class QVQEModel(tq.QuantumModule):
    def __init__(self, arch, hamil_info):
        super().__init__()
        self.arch = arch
        self.hamil_info = hamil_info
        self.n_wires = hamil_info["n_wires"]
        self.n_blocks = arch["n_blocks"]
        self.u3_layers = tq.QuantumModuleList()
        self.cu3_layers = tq.QuantumModuleList()
        for _ in range(self.n_blocks):
            self.u3_layers.append(
                tq.Op1QAllLayer(
                    op=tq.U3,
                    n_wires=self.n_wires,
                    has_params=True,
                    trainable=True,
                )
            )
            self.cu3_layers.append(
                tq.Op2QAllLayer(
                    op=tq.CU3,
                    n_wires=self.n_wires,
                    has_params=True,
                    trainable=True,
                    circular=True,
                )
            )

    def forward(self):
        qdev = tq.QuantumDevice(
            n_wires=self.n_wires, bsz=1, device=next(self.parameters()).device
        )

        for k in range(self.n_blocks):
            self.u3_layers[k](qdev)
            self.cu3_layers[k](qdev)

        expval = 0
        for hamil in self.hamil_info["hamil_list"]:
            expval += (
                expval_joint_analytical(qdev, observable=hamil["pauli_string"])
                * hamil["coeff"]
            )

        return expval
