"""MambaSight for Allen Natural Movie One. Requires PyTorch.

    from model import Model
    model = Model()
    prediction = model(spikes)  # float32 [B, 256, 100] -> [B, 1, 76, 152]

The model starts with randomly initialized parameters.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class LearnableLatencyAlign(nn.Module):
    """Per-channel local temporal alignment before population mixing."""

    def __init__(self, channels, max_shift=4):
        super().__init__()
        self.channels = int(channels)
        self.max_shift = int(max_shift)
        kernel_size = self.max_shift * 2 + 1
        logits = torch.full((self.channels, kernel_size), -4.0)
        logits[:, self.max_shift] = 4.0
        self.logits = nn.Parameter(logits)

    def forward(self, x):
        if self.max_shift <= 0:
            return x
        weight = torch.softmax(self.logits, dim=-1).unsqueeze(1)
        y = F.conv1d(
            x.transpose(1, 2),
            weight,
            padding=self.max_shift,
            groups=self.channels,
        )
        return y.transpose(1, 2)


class SelectiveSSMBlock(nn.Module):
    """Selective state update with a causal convolution and an explicit PyTorch scan."""

    def __init__(
        self,
        dim,
        state_dim=16,
        conv_kernel=5,
        expand=2,
        dropout=0.0,
    ):
        super().__init__()
        self.dim = int(dim)
        self.inner_dim = int(dim * expand)
        self.state_dim = int(state_dim)
        self.conv_kernel = int(conv_kernel)

        self.norm = nn.LayerNorm(dim)
        self.in_proj = nn.Linear(dim, self.inner_dim * 2)
        self.dwconv = nn.Conv1d(
            self.inner_dim,
            self.inner_dim,
            kernel_size=self.conv_kernel,
            padding=self.conv_kernel - 1,
            groups=self.inner_dim,
        )
        self.dt_proj = nn.Linear(self.inner_dim, self.inner_dim)
        self.b_proj = nn.Linear(self.inner_dim, self.state_dim)
        self.c_proj = nn.Linear(self.inner_dim, self.state_dim)

        base = torch.arange(1, self.state_dim + 1, dtype=torch.float32)
        self.log_a = nn.Parameter(torch.log(base).repeat(self.inner_dim, 1))
        self.d_skip = nn.Parameter(torch.ones(self.inner_dim))
        self.dt_bias = nn.Parameter(torch.full((self.inner_dim,), -2.0))

        self.out_proj = nn.Linear(self.inner_dim, dim)
        self.dropout = nn.Dropout(dropout)

    def _causal_conv(self, x):
        y = self.dwconv(x.transpose(1, 2))
        y = y[..., : x.shape[1]]
        return y.transpose(1, 2)

    def forward(self, x):
        residual = x
        x = self.norm(x)
        u, gate = self.in_proj(x).chunk(2, dim=-1)
        u = F.silu(self._causal_conv(u))

        dt = F.softplus(self.dt_proj(u) + self.dt_bias) + 1e-4
        b = self.b_proj(u)
        c = self.c_proj(u)
        a = -torch.exp(self.log_a).to(device=u.device, dtype=u.dtype)
        d_skip = self.d_skip.to(device=u.device, dtype=u.dtype)

        batch_size, seq_len, _ = u.shape
        state = torch.zeros(
            batch_size,
            self.inner_dim,
            self.state_dim,
            device=u.device,
            dtype=u.dtype,
        )
        outputs = []
        for t in range(seq_len):
            u_t = u[:, t]
            dt_t = dt[:, t]
            b_t = b[:, t]
            c_t = c[:, t]
            d_a = torch.exp(dt_t.unsqueeze(-1) * a.unsqueeze(0))
            d_b = dt_t.unsqueeze(-1) * b_t.unsqueeze(1)
            state = state * d_a + u_t.unsqueeze(-1) * d_b
            y_t = (state * c_t.unsqueeze(1)).sum(dim=-1) + d_skip * u_t
            outputs.append(y_t)

        y = torch.stack(outputs, dim=1)
        y = y * F.silu(gate)
        y = self.out_proj(y)
        return residual + self.dropout(y)


class TemporalReadout(nn.Module):
    def __init__(self, dim, hidden_dim=None, num_heads=4, dropout=0.1):
        super().__init__()
        self.dim = int(dim)
        hidden_dim = hidden_dim or dim
        self.hidden_dim = int(hidden_dim)
        self.num_heads = int(num_heads)
        self.proj_in = nn.Linear(dim, hidden_dim) if hidden_dim != dim else nn.Identity()
        self.blocks = nn.ModuleList([
            nn.Sequential(
                nn.Conv1d(hidden_dim, hidden_dim, kernel_size=3, padding=1, dilation=1, groups=hidden_dim),
                nn.Conv1d(hidden_dim, hidden_dim, kernel_size=1),
                nn.GELU(),
                nn.Dropout(dropout),
            ),
            nn.Sequential(
                nn.Conv1d(hidden_dim, hidden_dim, kernel_size=3, padding=2, dilation=2, groups=hidden_dim),
                nn.Conv1d(hidden_dim, hidden_dim, kernel_size=1),
                nn.GELU(),
                nn.Dropout(dropout),
            ),
        ])
        self.norm = nn.LayerNorm(hidden_dim)
        self.score = nn.Linear(hidden_dim, self.num_heads)
        self.head_proj = nn.Linear(hidden_dim * self.num_heads, dim)

    def forward(self, x):
        x = self.proj_in(x)
        y = x.transpose(1, 2)
        for block in self.blocks:
            y = y + block(y)
        x = self.norm(y.transpose(1, 2))
        weights = torch.softmax(self.score(x), dim=1)
        pooled = torch.einsum("bth,btd->bhd", weights, x)
        pooled = pooled.reshape(pooled.shape[0], self.num_heads * self.hidden_dim)
        return self.head_proj(pooled)


class DecoderBlock(nn.Module):
    def __init__(self, in_channels, out_channels):
        super().__init__()
        groups = min(8, out_channels)
        self.block = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1),
            nn.GroupNorm(groups, out_channels),
            nn.GELU(),
            nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1),
            nn.GroupNorm(groups, out_channels),
            nn.GELU(),
        )

    def forward(self, x):
        return self.block(x)


class RefinementBlock(nn.Module):
    def __init__(self, channels=32):
        super().__init__()
        groups = min(8, channels)
        self.block = nn.Sequential(
            nn.Conv2d(channels, channels, kernel_size=3, padding=1),
            nn.GroupNorm(groups, channels),
            nn.GELU(),
            nn.Conv2d(channels, channels, kernel_size=3, padding=1),
            nn.GroupNorm(groups, channels),
        )
        self.act = nn.GELU()

    def forward(self, x):
        return self.act(x + self.block(x))


class SpikeEncoder(nn.Module):
    def __init__(
        self,
        in_chans,
        embed_dim=256,
        depth=4,
        state_dim=16,
        conv_kernel=5,
        dropout=0.0,
        learn_latency=True,
        latency_max_shift=4,
    ):
        super().__init__()
        self.latency = (
            LearnableLatencyAlign(in_chans, latency_max_shift)
            if learn_latency and latency_max_shift > 0
            else nn.Identity()
        )
        self.input_proj = nn.Sequential(
            nn.LayerNorm(in_chans),
            nn.Linear(in_chans, embed_dim),
            nn.GELU(),
            nn.Linear(embed_dim, embed_dim),
        )
        self.blocks = nn.ModuleList([
            SelectiveSSMBlock(
                embed_dim,
                state_dim=state_dim,
                conv_kernel=conv_kernel,
                dropout=dropout,
            )
            for _ in range(depth)
        ])
        self.output_norm = nn.LayerNorm(embed_dim)

    def forward(self, x):
        x = self.latency(x)
        x = self.input_proj(x)
        for block in self.blocks:
            x = block(x)
        return self.output_norm(x)


class Model(nn.Module):
    """Four selective state-space blocks, four pooling heads and a spatial decoder."""

    def __init__(self):
        super().__init__()
        self.seq_len = 256
        self.nx, self.ny = 76, 152
        self.init_h, self.init_w = 10, 19
        self.base_channels = 96
        self.encoder = SpikeEncoder(in_chans=100)
        self.temporal_readout = TemporalReadout(256, num_heads=4)
        self.latent_proj = nn.Sequential(
            nn.Linear(256, 96 * 10 * 19),
            nn.GELU(),
            nn.Dropout(0.1),
        )
        self.up1 = DecoderBlock(96, 192)
        self.up2 = DecoderBlock(192, 128)
        self.up3 = DecoderBlock(128, 64)
        self.refine = nn.Sequential(
            nn.Conv2d(64, 32, kernel_size=3, padding=1),
            nn.GroupNorm(8, 32),
            nn.GELU(),
            *(RefinementBlock(32) for _ in range(3)),
            nn.Conv2d(32, 16, kernel_size=3, padding=1),
            nn.GroupNorm(4, 16),
            nn.GELU(),
            nn.Conv2d(16, 1, kernel_size=1),
        )

    def forward(self, x):
        if x.ndim != 3 or x.shape[1:] != (self.seq_len, 100):
            raise ValueError(f"Expected [B, 256, 100], received {tuple(x.shape)}")
        pooled = self.temporal_readout(self.encoder(x))
        batch_size = x.shape[0]
        x = self.latent_proj(pooled)
        x = x.view(batch_size, self.base_channels, self.init_h, self.init_w)

        x = F.interpolate(x, scale_factor=2, mode="bilinear", align_corners=False)
        x = self.up1(x)
        x = F.interpolate(x, scale_factor=2, mode="bilinear", align_corners=False)
        x = self.up2(x)
        x = F.interpolate(x, scale_factor=2, mode="bilinear", align_corners=False)
        x = self.up3(x)

        if x.shape[-2:] != (self.nx, self.ny):
            x = F.interpolate(x, size=(self.nx, self.ny), mode="bilinear", align_corners=False)

        return torch.sigmoid(self.refine(x))
