"""
Configurable Multi-Layer Perceptron for MNIST digit classification.

Every architectural decision is driven by config — no hardcoded values.
Swap activation, depth, width, dropout, batch norm via config.yaml.
"""

from __future__ import annotations

import torch
import torch.nn as nn

ACTIVATIONS: dict[str, type[nn.Module]] = {
    "relu": nn.ReLU,
    "leaky_relu": nn.LeakyReLU,
    "gelu": nn.GELU,
    "elu": nn.ELU,
    "selu": nn.SELU,
    "mish": nn.Mish,
    "silu": nn.SiLU,
    "tanh": nn.Tanh,
}


def build_block(
    in_features: int,
    out_features: int,
    activation: nn.Module,
    dropout_rate: float,
    use_batch_norm: bool,
) -> nn.Sequential:
    """Build a single MLP block: Linear → BN → Activation → Dropout."""
    layers: list[nn.Module] = [nn.Linear(in_features, out_features)]
    if use_batch_norm:
        layers.append(nn.BatchNorm1d(out_features))
    layers.append(activation)
    if dropout_rate > 0.0:
        layers.append(nn.Dropout(p=dropout_rate))
    return nn.Sequential(*layers)


class MLP(nn.Module):
    """
    Fully configurable Multi-Layer Perceptron.

    Architecture: Input → [Linear → BN → Activation → Dropout] × N → Output

    Args:
        input_size:      Number of input features (784 for MNIST).
        hidden_layers:   List of hidden layer sizes, e.g. [512, 256, 128].
        output_size:     Number of output classes (10 for MNIST).
        activation:      Activation name from ACTIVATIONS map.
        dropout_rate:    Dropout probability applied after each hidden layer.
        use_batch_norm:  Whether to apply BatchNorm1d after each linear layer.
        weight_init:     Weight initialization strategy: "he", "xavier", "default".
    """

    def __init__(
        self,
        input_size: int = 784,
        hidden_layers: list[int] = None,
        output_size: int = 10,
        activation: str = "gelu",
        dropout_rate: float = 0.3,
        use_batch_norm: bool = True,
        weight_init: str = "he",
    ) -> None:
        super().__init__()

        if hidden_layers is None:
            hidden_layers = [512, 256, 128]

        if activation not in ACTIVATIONS:
            raise ValueError(f"Unknown activation '{activation}'. Choose from: {list(ACTIVATIONS)}")

        act_fn = ACTIVATIONS[activation]()

        layer_sizes = [input_size] + hidden_layers
        blocks: list[nn.Module] = []

        for i in range(len(layer_sizes) - 1):
            blocks.append(
                build_block(
                    in_features=layer_sizes[i],
                    out_features=layer_sizes[i + 1],
                    activation=ACTIVATIONS[activation](),
                    dropout_rate=dropout_rate,
                    use_batch_norm=use_batch_norm,
                )
            )

        blocks.append(nn.Linear(layer_sizes[-1], output_size))

        self.network = nn.Sequential(*blocks)
        self._init_weights(weight_init)

    def _init_weights(self, strategy: str) -> None:
        for module in self.modules():
            if isinstance(module, nn.Linear):
                if strategy == "he":
                    nn.init.kaiming_normal_(module.weight, nonlinearity="relu")
                elif strategy == "xavier":
                    nn.init.xavier_uniform_(module.weight)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.network(x)

    def count_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

    @classmethod
    def from_config(cls, cfg: dict) -> "MLP":
        model_cfg = cfg["model"]
        return cls(
            input_size=model_cfg["input_size"],
            hidden_layers=model_cfg["hidden_layers"],
            output_size=model_cfg["output_size"],
            activation=model_cfg["activation"],
            dropout_rate=model_cfg["dropout_rate"],
            use_batch_norm=model_cfg["use_batch_norm"],
            weight_init=model_cfg["weight_init"],
        )
