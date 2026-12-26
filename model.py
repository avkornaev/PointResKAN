"""Steady Point-ResKAN, reconstructed from arXiv:2611.39467v1, Fig. 2 and §IV.2."""

import torch
from torch import Tensor, nn


def jacobi_basis(z: Tensor) -> Tensor:
    """Concatenate P0, P1 and P2 for alpha = beta = 1 in degree-major order."""
    return torch.cat((torch.ones_like(z), 2 * z, 0.75 * (5 * z.square() - 1)), dim=-1)


class JacobiLayer(nn.Module):
    """Equation (13). Each edge has three polynomial coefficients."""

    def __init__(self, in_features: int, out_features: int, residual: bool = True):
        super().__init__()
        # Reconstruction choice: nn.Linear's default initialization, including
        # Jacobi coefficients. The original initialization was not specified.
        self.polynomial = nn.Linear(3 * in_features, out_features, bias=False)
        self.skip = nn.Linear(in_features, out_features) if residual else None

    def forward(self, x: Tensor) -> Tensor:
        mapped = self.polynomial(jacobi_basis(x.tanh()))
        return mapped if self.skip is None else mapped + self.skip(x)


class PointResKAN(nn.Module):
    """Map two dense point clouds to ordered [p, u, v, w] at domain points.

    Inputs are already preprocessed. The two sets can have different lengths.
    Setting residual=False removes only the five affine paths.
    """

    def __init__(self, residual: bool = True):
        super().__init__()
        self.local = nn.Sequential(
            nn.Linear(3, 32),
            JacobiLayer(32, 64, residual),
            JacobiLayer(64, 128, residual),
            JacobiLayer(128, 256, residual),
        )
        self.geometry = JacobiLayer(256, 512, residual)
        self.inflow = nn.Sequential(nn.Linear(7, 32), JacobiLayer(32, 256, residual))
        # v1 Fig. 2 and IV.2 give widths. The hidden decoder activation is
        # unspecified. We choose tanh, a linear output, no dropout or norm layers.
        # Removing the five skips is our ablation, not a replica of KA-PointNet.
        self.decoder = nn.Sequential(
            nn.Linear(1024, 512), nn.Tanh(),
            nn.Linear(512, 256), nn.Tanh(),
            nn.Linear(256, 128), nn.Tanh(),
            nn.Linear(128, 4),
        )

    @staticmethod
    def _check_clouds(x: Tensor, inlet: Tensor) -> None:
        if x.ndim != 3 or x.size(-1) != 3 or not x.size(1):
            raise ValueError("Expected a nonempty domain cloud [B, N, 3]")
        if inlet.ndim != 3 or inlet.size(-1) != 7 or not inlet.size(1):
            raise ValueError("Expected a nonempty inlet cloud [B, M, 7]")
        if x.size(0) != inlet.size(0):
            raise ValueError("Domain and inlet batch sizes must match")

    def _decode(self, local: Tensor, context: Tensor) -> Tensor:
        global_features = context.unsqueeze(1).expand(-1, local.size(1), -1)
        return self.decoder(torch.cat((local, global_features), dim=-1))

    def forward(self, x: Tensor, inlet: Tensor) -> Tensor:
        """Differentiable training path, pooling over points within each case."""
        self._check_clouds(x, inlet)
        local = self.local(x)
        geometry = self.geometry(local).amax(dim=1)
        inflow = self.inflow(inlet).amax(dim=1)
        return self._decode(local, torch.cat((geometry, inflow), dim=-1))

    @torch.no_grad()
    def encode_context(self, x: Tensor, inlet: Tensor, chunk_size: int) -> Tensor:
        """Pool the complete domain and inlet into one frozen [B, 768] tensor."""
        self._check_clouds(x, inlet)
        if chunk_size < 1:
            raise ValueError("chunk_size must be positive")

        def pool(points, encode):
            chunks = iter(points.split(chunk_size, dim=1))
            maximum = encode(next(chunks)).amax(dim=1)
            for block in chunks:
                maximum = torch.maximum(maximum, encode(block).amax(dim=1))
            return maximum

        geometry = pool(x, lambda block: self.geometry(self.local(block)))
        inflow = pool(inlet, self.inflow)
        return torch.cat((geometry, inflow), dim=-1)

    def decode_queries(self, query: Tensor, context: Tensor) -> Tensor:
        """Evaluate at new coordinates with the same context, preserving query gradients."""
        return self._decode(self.local(query), context)

    @torch.no_grad()
    def forward_chunked(self, x: Tensor, inlet: Tensor, chunk_size: int) -> Tensor:
        """Two passes preserve full-cloud maxima without storing all local features."""
        context = self.encode_context(x, inlet, chunk_size)
        return torch.cat(
            [self.decode_queries(block, context) for block in x.split(chunk_size, dim=1)],
            dim=1,
        )
