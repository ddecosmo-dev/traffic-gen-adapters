"""CVAE infiller, preserving upstream map/interaction decoder and endpoint bridge."""
from __future__ import annotations

import torch
from torch_geometric.data import Batch

from pipeline.infilling_pipeline import TrajInfill
from cvae_ext.core import SceneLatentCVAE, diagonal_kl, reparameterize


class CVAETrajInfill(TrajInfill):
    def __init__(self, args, **kwargs):
        super().__init__(args, **kwargs)
        self.latent = SceneLatentCVAE(self.hidden_dim, args.latent_dim, self.num_infill_steps)
        self.kl_beta = args.kl_beta
        self.kl_warmup_epochs = args.kl_warmup_epochs
        self.validation_samples = args.validation_samples

    def _context(self, data, initial, final):
        mask = data['agent']['mask']
        enc = self.qcnet_mapencoder(data)
        if isinstance(data, Batch):
            actor_batch = data['agent']['batch'][mask]
            map_batch = data['map_polygon']['batch']
            scene_count = data.num_graphs
        else:
            actor_batch = torch.zeros(len(initial), dtype=torch.long, device=initial.device)
            map_batch = actor_batch.new_zeros(len(enc['x_pl']))
            scene_count = 1
        actor_ctx, scene_ctx, prior = self.latent.context(
            enc['x_pl'], map_batch, initial, final, data['agent']['type'][mask],
            actor_batch, scene_count)
        return enc, actor_batch, scene_count, actor_ctx, scene_ctx, prior

    def _decode(self, data, context, initial, final, modes, z):
        enc, actor_batch, _, actor_ctx, _, _ = context
        tokens = self.latent.decoder_tokens(actor_ctx, actor_batch, z)
        return self.infiller(data, enc, initial, final, mode=modes, latent_context=tokens)

    def sample_trajectories(self, data, initial, final, num_samples=1, mode=0,
                            generator=None, use_prior_mean=False):
        context = self._context(data, initial, final)
        p_mean, p_logvar = context[-1]
        modes = (mode.to(initial.device).long() if torch.is_tensor(mode) else
                 torch.full((len(initial),), mode, device=initial.device, dtype=torch.long))
        samples = []
        for _ in range(num_samples):
            z = p_mean if use_prior_mean else reparameterize(p_mean, p_logvar, generator)
            samples.append(self._decode(data, context, initial, final, modes, z))
        return torch.cat(samples, dim=1)

    def infill_trajectory(self, data, init_state, final_state, mode=0):
        return self.sample_trajectories(data, init_state, final_state, mode=mode)

    def forward(self, data):
        initial, final = self.ground_truth_endpoints(data)
        return self.infill_trajectory(data, initial, final)

    def training_step(self, data, batch_idx):
        mask = data['agent']['mask']
        valid = data['agent']['predict_mask'][mask, self.init_timestep:]
        target = data['agent']['target'][mask, :, :self.output_dim]
        initial, final = self.ground_truth_endpoints(data, mask)
        context = self._context(data, initial, final)
        _, actor_batch, scene_count, _, scene_ctx, (p_mean, p_logvar) = context
        q_mean, q_logvar = self.latent.posterior_parameters(
            scene_ctx, target, valid, initial, final, actor_batch, scene_count)
        modes = torch.multinomial(initial.new_full((4,), 0.25), len(initial), replacement=True)
        prediction = self._decode(data, context, initial, final, modes,
                                  reparameterize(q_mean, q_logvar))
        reconstruction = self.trajectory_loss(prediction, target, valid)
        # Match the published implementation's smoothing objective exactly.
        delta = prediction[:, :, 1:] - prediction[:, :, :-1]
        smooth = torch.norm(delta, p=2, dim=-1).mean(dim=-1) * valid[:, 1:]
        smooth = (smooth.sum(0) / valid[:, 1:].sum(0).clamp_min(1)).mean()
        kl = diagonal_kl(q_mean, q_logvar, p_mean, p_logvar).mean()
        warmup = min(1., (self.current_epoch + 1) / max(1, self.kl_warmup_epochs))
        loss = reconstruction + 0.5 * smooth + self.kl_beta * warmup * kl
        for key, value in dict(reconstruction=reconstruction, smoothing=smooth,
                               kl=kl, beta=self.kl_beta * warmup, loss=loss).items():
            self.log('train/' + key, value, on_step=True, on_epoch=True,
                     batch_size=scene_count, prog_bar=key == 'loss')
        return loss

    def validation_step(self, data, batch_idx):
        # Select on prior samples, never on a posterior that has seen the target.
        mask = data['agent']['mask']
        initial, final = self.ground_truth_endpoints(data, mask)
        prediction = self.sample_trajectories(
            data, initial, final, num_samples=self.validation_samples)
        target = data['agent']['target'][mask, :, :2]
        valid = data['agent']['predict_mask'][mask, self.init_timestep:]
        ade = ((prediction - target[:, None]).norm(dim=-1) * valid[:, None]).sum(-1)
        ade = ade / valid.sum(-1).clamp_min(1)[:, None]
        actor_batch = (data['agent']['batch'][mask] if isinstance(data, Batch)
                       else mask.new_zeros(mask.sum(), dtype=torch.long))
        scores = [ade[actor_batch == i].mean(0).min()
                  for i in actor_batch.unique()]
        score = torch.stack(scores).mean()
        self.log('val_prior_scene_ade', score, on_step=False, on_epoch=True,
                 batch_size=len(scores), prog_bar=True)

    @staticmethod
    def add_model_specific_args(parser, training=True, prefix=''):
        TrajInfill.add_model_specific_args(parser, training, prefix)
        group = parser.add_argument_group('CVAE')
        group.add_argument('--latent_dim', type=int, default=16)
        group.add_argument('--kl_beta', type=float, default=0.01)
        group.add_argument('--kl_warmup_epochs', type=int, default=5)
        group.add_argument('--validation_samples', type=int, default=4)
        return parser

