"""Packed inference for variable-length axial attention on supported CUDA devices."""

from dataclasses import dataclass
import torch


@dataclass
class Layout:
    shape: tuple
    index: torch.Tensor
    position: torch.Tensor
    time_cu: torch.Tensor
    group_order: torch.Tensor
    group_inverse: torch.Tensor
    group_cu: torch.Tensor


def make_layout(valid, groups):
    b, s, n = valid.shape
    assert bool((groups[valid.any(-1)] >= 0).all())
    index = valid.flatten().nonzero().flatten()
    time_lengths = valid.sum(-1).flatten()
    time_lengths = time_lengths[time_lengths > 0].to(torch.int32)
    # Sort by example, time, group, then stream; separate groups remain isolated.
    example = index // (s * n)
    stream = (index // n) % s
    position = index % n
    gid = groups[example, stream]
    group_span = int(groups.max().item()) + 1
    key = (example * n + position) * group_span + gid
    order = key.argsort(stable=True)
    _, gl = torch.unique_consecutive(key[order], return_counts=True)
    gl = gl.to(torch.int32)

    def cu(lengths):
        return torch.cat(
            (
                torch.zeros(1, device=valid.device, dtype=torch.int32),
                lengths.cumsum(0, dtype=torch.int32),
            )
        )

    return Layout(
        (b, s, n), index, position, cu(time_lengths), order, order.argsort(), cu(gl)
    )


def attention(module, x, layout, axis, first):
    q = module.q_proj(x).reshape(-1, module.num_heads, module.head_dim)
    k = module.k_proj(x).reshape_as(q)
    v = module.v_proj(x).reshape_as(q)
    initial = v if first is None else first
    if module.value_residual_lambdas is not None:
        lambdas = module.value_residual_lambdas.to(v.dtype)
        v = lambdas[0] * initial + lambdas[1] * v
    if module.rope:
        inv = 1.0 / (
            10000.0
            ** (
                torch.arange(0, module.head_dim, 2, device=q.device).float()
                / module.head_dim
            )
        )
        angles = layout.position.float()[:, None] * inv
        angles = torch.cat((angles, angles), -1)[:, None]
        cos, sin = angles.cos().to(q.dtype), angles.sin().to(q.dtype)

        def rotate(t):
            a, b = t.chunk(2, -1)
            return torch.cat((-b, a), -1)

        q, k = q * cos + rotate(q) * sin, k * cos + rotate(k) * sin
    if axis == "time":
        cu, maximum = layout.time_cu, layout.shape[2]
    else:
        cu, maximum = layout.group_cu, layout.shape[1]
    out = torch.ops.aten._flash_attention_forward(
        q.contiguous(),
        k.contiguous(),
        v.contiguous(),
        cu,
        cu,
        maximum,
        maximum,
        0.0,
        False,
        False,
        scale=module.softmax_scale,
    )[0]
    if module.gated_axial_attention:
        out = out * torch.sigmoid(module.attention_gate(x)).unsqueeze(-1)
    return module.out_proj(out.reshape_as(x)), initial


def flash_supported(z):
    """Use the validated private operator ABI; other devices/dtypes stay dense."""
    return (
        z.is_cuda
        and z.dtype in (torch.bfloat16, torch.float16)
        and torch.__version__.split("+")[0] == "2.7.1"
        and torch.backends.cuda.is_flash_attention_available()
        and hasattr(torch.ops.aten, "_flash_attention_forward")
        and torch.cuda.get_device_capability(z.device)[0] >= 8
    )


def run_packed_blocks(blocks, z, token_valid, stream_group_ids):
    """Pack valid patches once, run both attention axes, then restore the dense grid."""
    layout = make_layout(token_valid.bool(), stream_group_ids)
    z = z.reshape(-1, z.shape[-1]).index_select(0, layout.index)
    first_time_value = first_group_value = None
    if layout.index.numel() == 0:
        return z.new_zeros((*layout.shape, z.shape[-1]))
    for block in blocks:
        norm = block.time_norm(z)
        out, first_time_value = attention(
            block.time_attn, norm, layout, "time", first_time_value
        )
        z = z + block.dropout(out)
        x = z.index_select(0, layout.group_order)
        norm = block.group_norm(x)
        out, first_group_value = attention(
            block.group_attn, norm, layout, "group", first_group_value
        )
        x = x + block.dropout(out)
        z = x.index_select(0, layout.group_inverse)
        z = z + block.ff(block.ff_norm(z))
    full = z.new_zeros((*layout.shape, z.shape[-1]))
    return full.reshape(-1, z.shape[-1]).index_copy(0, layout.index, z).reshape_as(full)
