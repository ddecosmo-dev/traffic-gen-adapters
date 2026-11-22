"""
backbone.py
The network shared by the generative infillers.

It is the TrafficDiffuser deterministic infiller with three added inputs: the
noisy residual as a whole path, the noisy residual per step, and the noise
level. The last layer of each added module starts at zero, so with the baseline
weights loaded the network returns the deterministic prediction for any noisy
input. It predicts the clean residual (trajectory - bridge).

Needs the TrafficDiffuser repository on the import path:

    import infill
    infill.use_trafficdiffuser("/content/TrafficDiffuser")
    from infill.backbone import InfillBackbone

@author: Sevval
"""

from __future__ import annotations

import math
import os
from dataclasses import dataclass
from dataclasses import replace

import torch
import torch.nn as nn

from . import residual_space
from . import use_trafficdiffuser

if os.environ.get("TRAFFICDIFFUSER_REPO"):
    use_trafficdiffuser()
try:
    from layers import MLPLayer
    from layers import sinusoidal_embedding
    from module_trajectory_infill import Infiller
    from module_trajectory_infill import QCNetMapEncoder
except ImportError as error:
    raise ImportError(
        "infill.backbone needs the TrafficDiffuser repository. Call "
        "infill.use_trafficdiffuser(path) first, or set TRAFFICDIFFUSER_REPO."
    ) from error


# ==============================================================================
# Context
# ==============================================================================

@dataclass
class Context:
    """Everything about a batch that does not change between sampling steps.

    N is the number of vehicles in the batch (all scenes together). After
    Context.repeat(K) it is K times that, sample k in rows k N to (k + 1) N.
    """

    map_tokens: torch.Tensor       # (polygons, hidden)
    map_relation: torch.Tensor     # (map edges, hidden)
    map_edges: torch.Tensor        # (2, map edges): polygon index, vehicle index
    agent_relation: torch.Tensor   # (vehicle edges, hidden)
    agent_edges: torch.Tensor      # (2, vehicle edges)
    token: torch.Tensor            # (N, hidden): learned token + vehicle type
    bridge: torch.Tensor           # (N, steps, 2), local frame
    mode: torch.Tensor             # (N,), values 0 to 3
    gamma: torch.Tensor            # (N, steps, 1): endpoint weight for the mode
    init_state: torch.Tensor       # (N, 4): world x, y, heading, speed
    scene_index: torch.Tensor      # (N,): which scene each vehicle belongs to
    num_scenes: int

    @property
    def num_vehicles(self) -> int:
        return self.token.shape[0]

    def repeat(self, num_samples: int) -> "Context":
        """Return a context holding num_samples copies of every scene.

        The copies share the map tokens. Vehicles of one copy do not attend to
        vehicles of another, so each copy is an independent joint scene sample.
        """
        if num_samples == 1:
            return self
        n = self.num_vehicles
        offsets = torch.arange(num_samples, device=self.token.device) * n

        def tile(tensor):
            return tensor.repeat(num_samples, *([1] * (tensor.dim() - 1)))

        def tile_edges(edges, shift_source):
            shift = offsets.repeat_interleave(edges.shape[1])
            tiled = edges.repeat(1, num_samples)
            tiled[1] += shift
            if shift_source:
                tiled[0] += shift
            return tiled

        scene_offsets = (offsets // max(n, 1)) * self.num_scenes
        return replace(
            self,
            map_relation=tile(self.map_relation),
            map_edges=tile_edges(self.map_edges, shift_source=False),
            agent_relation=tile(self.agent_relation),
            agent_edges=tile_edges(self.agent_edges, shift_source=True),
            token=tile(self.token),
            bridge=tile(self.bridge),
            mode=tile(self.mode),
            gamma=tile(self.gamma),
            init_state=tile(self.init_state),
            scene_index=tile(self.scene_index) + scene_offsets.repeat_interleave(n),
            num_scenes=self.num_scenes * num_samples,
        )


# ==============================================================================
# Infiller with the added inputs
# ==============================================================================

class NoiseLevelEmbedding(nn.Module):
    """Embed the noise level s in [0, 1] (0 = pure noise, 1 = clean)."""

    def __init__(self, hidden_dim: int) -> None:
        super().__init__()
        half = hidden_dim // 2
        frequencies = torch.exp(-math.log(10000.0) * torch.arange(half) / half)
        self.register_buffer("frequencies", frequencies, persistent=False)
        self.mlp = nn.Sequential(
            nn.Linear(2 * half, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
        )

    def forward(self, s: torch.Tensor) -> torch.Tensor:
        angles = 1000.0 * s[:, None] * self.frequencies[None]
        return self.mlp(torch.cat((angles.sin(), angles.cos()), dim=-1))


class GenerativeInfiller(Infiller):
    """TrafficDiffuser's Infiller plus inputs for a noisy residual and a noise level."""

    def __init__(self, *args, input_scale=residual_space.DEFAULT_SIGMA, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        steps, hidden = self.num_infill_steps, self.hidden_dim
        self.xt_proj = MLPLayer(
            input_dim=steps * self.output_dim, hidden_dim=hidden, output_dim=hidden)
        self.xt_step_proj = nn.Linear(self.output_dim, hidden)
        self.s_emb = NoiseLevelEmbedding(hidden)
        # The noisy residual is divided by this before it enters the network.
        # It is a fixed input scaling, not the noise scale of any model.
        self.register_buffer("input_scale", torch.tensor(input_scale, dtype=torch.float))
        for last_layer in (self.xt_proj.mlp[-1], self.xt_step_proj, self.s_emb.mlp[-1]):
            nn.init.zeros_(last_layer.weight)
            nn.init.zeros_(last_layer.bias)

    def encode_context(self, data, map_tokens, init_state, final_state, mode) -> Context:
        """Build the graphs and the bridge. Call once per batch."""
        start_position = init_state[..., :self.input_dim]
        start_heading = init_state[..., 2]
        map_relation, map_edges, agent_relation, agent_edges = self._relation_inputs(
            data, start_position, start_heading)

        agent_mask = data['agent']['mask']
        token = self.mode_emb.weight.repeat(start_position.shape[0], 1)
        token = token + self.type_a_emb(data['agent']['type'][agent_mask].long())

        if 'batch' in data['agent']:
            scene_index = data['agent']['batch'][agent_mask]
            num_scenes = int(data.num_graphs)
        else:
            scene_index = torch.zeros_like(mode)
            num_scenes = 1
        return Context(
            map_tokens=map_tokens,
            map_relation=map_relation,
            map_edges=map_edges,
            agent_relation=agent_relation,
            agent_edges=agent_edges,
            token=token,
            bridge=residual_space.bridge(init_state, final_state, self.num_infill_steps),
            mode=mode,
            gamma=residual_space.endpoint_weight(mode, self.num_infill_steps),
            init_state=init_state,
            scene_index=scene_index,
            num_scenes=num_scenes,
        )

    def _stages(self, context: Context, x_noisy=None, s=None):
        """Run both stages. Return the weighted stage-1 and stage-2 outputs, each (N, steps, 2)."""
        n, steps = context.num_vehicles, self.num_infill_steps
        token_extra, step_extra, level = 0.0, 0.0, 0.0
        if x_noisy is not None:
            if s is None:
                raise ValueError("A noisy residual needs its noise level s.")
            s = torch.as_tensor(s, dtype=x_noisy.dtype, device=x_noisy.device)
            scaled = x_noisy / self.input_scale
            level = self.s_emb(s.expand(n))
            token_extra = self.xt_proj(scaled.reshape(n, -1)) + level
            step_extra = self.xt_step_proj(scaled)

        bridge_emb = self.bridge_proj(context.bridge.reshape(n, -1))
        m = context.token
        for i in range(self.num_layers):
            m = m + bridge_emb + token_extra
            m = self.pl2m_propose_delta_attn_layers[i](
                (context.map_tokens, m), context.map_relation, context.map_edges)
            m = self.a2m_propose_delta_attn_layers[i](
                m, context.agent_relation, context.agent_edges)

        m = m.reshape(n, 1, self.hidden_dim)
        m = m + sinusoidal_embedding(steps, self.hidden_dim).to(m.device).unsqueeze(0)
        m = self.seq_encoder(m + step_extra)
        delta = context.gamma * self.to_propose_pos_delta(m).view(n, steps, self.output_dim)

        coarse = delta + context.bridge
        m = self.project_propose(coarse.reshape(n, -1))
        mode_emb = self.mode(context.mode)
        for i in range(self.num_layers):
            m = m + mode_emb + level
            m = self.pl2m_propose_attn_layers[i](
                (context.map_tokens, m), context.map_relation, context.map_edges)
            m = self.a2m_propose_attn_layers[i](
                m, context.agent_relation, context.agent_edges)
        refinement = context.gamma * self.to_propose_pos(m).view(n, steps, self.output_dim)
        return delta, refinement


# ==============================================================================
# Backbone: map encoder + infiller
# ==============================================================================

class InfillBackbone(nn.Module):
    """Map encoder (frozen) and GenerativeInfiller, loaded from the baseline checkpoint.

    Typical use, for any of the generative models:

        backbone = InfillBackbone.from_baseline_checkpoint(path)
        init_state, final_state = backbone.recorded_endpoints(data)
        context = backbone.encode_context(data, init_state, final_state, mode)
        x1, valid = backbone.recorded_residual(data, context)
        x1_hat = backbone.predict_x1(context, x_noisy, s)
    """

    def __init__(self, args, input_scale=residual_space.DEFAULT_SIGMA) -> None:
        super().__init__()
        self.init_timestep = args.init_timestep
        self.num_infill_steps = args.num_infill_steps
        self.output_dim = args.output_dim
        # Same attribute names as TrajInfill, so its state dict loads directly.
        self.qcnet_mapencoder = QCNetMapEncoder(
            dataset=args.dataset,
            input_dim=args.input_dim,
            hidden_dim=args.hidden_dim,
            init_timestep=0,
            pl2pl_radius=args.pl2pl_radius,
            num_freq_bands=args.num_freq_bands,
            num_layers=args.num_map_layers,
            num_heads=args.num_heads,
            head_dim=args.head_dim,
            dropout=args.dropout,
        )
        self.infiller = GenerativeInfiller(
            dataset=args.dataset,
            input_dim=args.input_dim,
            hidden_dim=args.hidden_dim,
            output_dim=args.output_dim,
            init_timestep=args.init_timestep,
            num_infill_steps=args.num_infill_steps,
            pl2m_radius=args.pl2m_radius,
            a2m_radius=args.a2m_radius,
            num_freq_bands=args.num_freq_bands,
            num_layers=args.num_dec_layers,
            num_heads=args.num_heads,
            head_dim=args.head_dim,
            dropout=args.dropout,
            input_scale=input_scale,
        )
        self.qcnet_mapencoder.requires_grad_(False)
        # Lightning does not call train() before fitting, so set the mode here as well.
        self.qcnet_mapencoder.eval()

    @classmethod
    def from_baseline_checkpoint(cls, path, map_location="cpu", **kwargs) -> "InfillBackbone":
        """Build the backbone and load the deterministic infiller's weights.

        path is the infiller checkpoint named in BEST_CHECKPOINTS.json. Raises
        if any baseline weight is missing or left over; the only weights not in
        the checkpoint are the added input layers, which start at zero output.
        """
        checkpoint = torch.load(path, map_location=map_location, weights_only=False)
        backbone = cls(checkpoint["hyper_parameters"]["args"], **kwargs)
        result = backbone.load_state_dict(checkpoint["state_dict"], strict=False)
        added = ("infiller.xt_proj.", "infiller.xt_step_proj.", "infiller.s_emb.",
                 "infiller.input_scale")
        not_loaded = [key for key in result.missing_keys if not key.startswith(added)]
        if not_loaded or result.unexpected_keys:
            raise RuntimeError(
                f"Checkpoint does not match the backbone. Missing: {not_loaded}. "
                f"Unexpected: {list(result.unexpected_keys)}.")
        return backbone

    def train(self, mode: bool = True) -> "InfillBackbone":
        """Keep the frozen map encoder in evaluation mode (no dropout)."""
        super().train(mode)
        self.qcnet_mapencoder.eval()
        return self

    # --------------------------------------------------------------------------
    # Data
    # --------------------------------------------------------------------------

    def recorded_endpoints(self, data):
        """Return the recorded start and goal states, each (N, 4).

        Same as TrajInfill.ground_truth_endpoints: world x, world y, heading,
        and speed / 15 - 1.
        """
        mask = data['agent']['mask']
        first = self.init_timestep
        positions = data['agent']['position'][mask, first:, :2]
        headings = data['agent']['heading'][mask, first:]
        speeds = torch.norm(data['agent']['velocity'][mask, first:], p=2, dim=-1) / 15 - 1
        init_state = torch.cat((positions[:, 0], headings[:, :1], speeds[:, :1]), dim=-1)
        final_state = torch.cat((positions[:, -1], headings[:, -1:], speeds[:, -1:]), dim=-1)
        return init_state, final_state

    def recorded_residual(self, data, context: Context):
        """Return the training target x1 = recorded trajectory - bridge, and its mask.

        x1 is (N, steps, 2) in the local frame; the mask is (N, steps), the
        baseline's predict_mask. Use with a context that was not repeated.
        """
        mask = data['agent']['mask']
        target = data['agent']['target'][mask, :, :self.output_dim]
        valid = data['agent']['predict_mask'][mask, self.init_timestep:]
        return target - context.bridge, valid

    # --------------------------------------------------------------------------
    # Network
    # --------------------------------------------------------------------------

    def encode_context(self, data, init_state, final_state, mode) -> Context:
        """Encode the map and build the graphs. Call once per batch.

        mode is an int or a tensor (N,) with values 0 to 3: which endpoints are
        fixed (0 both, 1 start, 2 goal, 3 none).
        """
        if not torch.is_tensor(mode):
            mode = torch.full((init_state.shape[0],), mode)
        mode = mode.to(device=init_state.device, dtype=torch.long)
        with torch.no_grad():
            map_tokens = self.qcnet_mapencoder(data)['x_pl']
        return self.infiller.encode_context(data, map_tokens, init_state, final_state, mode)

    def predict_x1(self, context: Context, x_noisy=None, s=None) -> torch.Tensor:
        """Predict the clean residual, shape (N, steps, 2), local frame.

        x_noisy: the noisy residual (N, steps, 2), in metres.
        s: the share of signal in x_noisy, 0 = pure noise, 1 = clean. A float,
           or a tensor (N,) with one value per vehicle. All vehicles of a scene
           should share one value: use s_per_scene[context.scene_index].
           Flow matching passes t; diffusion passes sqrt(alpha_bar[k]).
        Without x_noisy and s, this is the deterministic baseline's residual.

        The output is multiplied by the endpoint weight of the mode, so it is 0
        wherever an endpoint is fixed.
        """
        delta, refinement = self.infiller._stages(context, x_noisy, s)
        return delta + refinement

    def deterministic_trajectory(self, context: Context) -> torch.Tensor:
        """Return the deterministic baseline's trajectory, (N, steps, 2), local frame."""
        delta, refinement = self.infiller._stages(context)
        return (delta + context.bridge) + refinement

    def to_trajectory(self, context: Context, residual: torch.Tensor, world: bool = False):
        """Turn a residual into a trajectory, in the local frame or in world coordinates."""
        trajectory = context.bridge + residual
        if world:
            trajectory = residual_space.to_world(trajectory, context.init_state)
        return trajectory
