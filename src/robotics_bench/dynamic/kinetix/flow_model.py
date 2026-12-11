import dataclasses
import functools

import einops
import flax.nnx as nnx
import jax
import jax.numpy as jnp


@dataclasses.dataclass(frozen=True)
class ModelConfig:
    channel_dim: int = 256
    channel_hidden_dim: int = 512
    token_hidden_dim: int = 64
    num_layers: int = 4
    action_chunk_size: int = 8
    simulated_delay: int | None = None


def posemb_sincos(
    pos: jax.Array, embedding_dim: int, min_period: float, max_period: float
) -> jax.Array:
    """Computes sine-cosine positional embedding vectors for scalar positions."""
    if embedding_dim % 2 != 0:
        raise ValueError(f"embedding_dim ({embedding_dim}) must be divisible by 2")

    fraction = jnp.linspace(0.0, 1.0, embedding_dim // 2)
    period = min_period * (max_period / min_period) ** fraction
    sinusoid_input = jnp.einsum(
        "i,j->ij",
        pos,
        1.0 / period * 2 * jnp.pi,
        precision=jax.lax.Precision.HIGHEST,
    )
    return jnp.concatenate([jnp.sin(sinusoid_input), jnp.cos(sinusoid_input)], axis=-1)


class MLPMixerBlock(nnx.Module):
    def __init__(
        self,
        token_dim: int,
        token_hidden_dim: int,
        channel_dim: int,
        channel_hidden_dim: int,
        *,
        rngs: nnx.Rngs,
    ):
        self.token_mix_in = nnx.Linear(
            token_dim, token_hidden_dim, use_bias=False, rngs=rngs
        )
        self.token_mix_out = nnx.Linear(
            token_hidden_dim, token_dim, use_bias=False, rngs=rngs
        )
        self.channel_mix_in = nnx.Linear(
            channel_dim, channel_hidden_dim, use_bias=False, rngs=rngs
        )
        self.channel_mix_out = nnx.Linear(
            channel_hidden_dim, channel_dim, use_bias=False, rngs=rngs
        )
        self.norm_1 = nnx.LayerNorm(
            channel_dim, use_scale=False, use_bias=False, rngs=rngs
        )
        self.norm_2 = nnx.LayerNorm(
            channel_dim, use_scale=False, use_bias=False, rngs=rngs
        )
        self.adaln_1 = nnx.Linear(
            channel_dim,
            3 * channel_dim,
            kernel_init=nnx.initializers.zeros_init(),
            rngs=rngs,
        )
        self.adaln_2 = nnx.Linear(
            channel_dim,
            3 * channel_dim,
            kernel_init=nnx.initializers.zeros_init(),
            rngs=rngs,
        )

    def __call__(self, x: jax.Array, adaln_cond: jax.Array) -> jax.Array:
        scale_1, shift_1, gate_1 = jnp.split(self.adaln_1(adaln_cond), 3, axis=-1)
        scale_2, shift_2, gate_2 = jnp.split(self.adaln_2(adaln_cond), 3, axis=-1)

        # token mix
        residual = x
        x = self.norm_1(x) * (1 + scale_1) + shift_1
        x = x.transpose(0, 2, 1)
        x = self.token_mix_in(x)
        x = nnx.gelu(x)
        x = self.token_mix_out(x)
        x = x.transpose(0, 2, 1)
        x = residual + gate_1 * x

        # channel mix
        residual = x
        x = self.norm_2(x) * (1 + scale_2) + shift_2
        x = self.channel_mix_in(x)
        x = nnx.gelu(x)
        x = self.channel_mix_out(x)
        x = residual + gate_2 * x
        return x


class FlowPolicy(nnx.Module):
    def __init__(
        self,
        *,
        obs_dim: int,
        action_dim: int,
        config: ModelConfig,
        rngs: nnx.Rngs,
    ):
        self.channel_dim = config.channel_dim
        self.action_dim = action_dim
        self.action_chunk_size = config.action_chunk_size
        self.simulated_delay = config.simulated_delay

        self.in_proj = nnx.Linear(action_dim + obs_dim, config.channel_dim, rngs=rngs)
        self.mlp_stack = [
            MLPMixerBlock(
                config.action_chunk_size,
                config.token_hidden_dim,
                config.channel_dim,
                config.channel_hidden_dim,
                rngs=rngs,
            )
            for _ in range(config.num_layers)
        ]
        self.time_mlp = nnx.Sequential(
            nnx.Linear(config.channel_dim, config.channel_dim, rngs=rngs),
            nnx.swish,
            nnx.Linear(config.channel_dim, config.channel_dim, rngs=rngs),
            nnx.swish,
        )
        self.final_norm = nnx.LayerNorm(
            config.channel_dim, use_scale=False, use_bias=False, rngs=rngs
        )
        self.final_adaln = nnx.Linear(
            config.channel_dim,
            2 * config.channel_dim,
            kernel_init=nnx.initializers.zeros_init(),
            rngs=rngs,
        )
        self.out_proj = nnx.Linear(config.channel_dim, action_dim, rngs=rngs)

    def __call__(self, obs: jax.Array, x_t: jax.Array, time: jax.Array) -> jax.Array:
        assert x_t.shape == (obs.shape[0], self.action_chunk_size, self.action_dim), (
            x_t.shape
        )
        if time.ndim == 1:
            time = time[:, None]
        time = jnp.broadcast_to(time, (obs.shape[0], self.action_chunk_size))
        time_emb = jax.vmap(
            functools.partial(
                posemb_sincos,
                embedding_dim=self.channel_dim,
                min_period=4e-3,
                max_period=4.0,
            )
        )(time)
        time_emb = self.time_mlp(time_emb)
        obs = einops.repeat(obs, "b e -> b c e", c=self.action_chunk_size)
        x = jnp.concatenate([x_t, obs], axis=-1)
        x = self.in_proj(x)
        for mlp in self.mlp_stack:
            x = mlp(x, time_emb)
        assert x.shape == (obs.shape[0], self.action_chunk_size, self.channel_dim), (
            x.shape
        )
        scale, shift = jnp.split(self.final_adaln(time_emb), 2, axis=-1)
        x = self.final_norm(x) * (1 + scale) + shift
        x = self.out_proj(x)
        return x

    def action(self, rng: jax.Array, obs: jax.Array, num_steps: int) -> jax.Array:
        dt = 1 / num_steps

        def step(carry, _):
            x_t, time = carry
            v_t = self(obs, x_t, time)
            return (x_t + dt * v_t, time + dt), None

        noise = jax.random.normal(
            rng, shape=(obs.shape[0], self.action_chunk_size, self.action_dim)
        )
        (x_1, _), _ = jax.lax.scan(step, (noise, 0.0), length=num_steps)
        assert x_1.shape == (obs.shape[0], self.action_chunk_size, self.action_dim), (
            x_1.shape
        )
        return x_1
