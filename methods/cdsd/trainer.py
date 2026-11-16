"""UNETR++ research trainer. Import after placing the pinned upstream on sys.path.

The architecture, augmentation and ordinary iteration remain upstream code. This
subclass supplies an explicit patient split and an optional auxiliary loss. A
single checkpoint embeds backbone, optimizer and CDSD recovery state together;
the JSON sidecar is an audit index of that same checkpoint, not another source
of mutable training state.
"""
import copy
import hashlib
import json
import os
import pickle
import random
import tempfile
from collections import OrderedDict
from contextlib import contextmanager, nullcontext
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torch.cuda.amp import autocast

from unetr_pp.training.network_training.unetr_pp_trainer_lung import unetr_pp_trainer_lung
from unetr_pp.utilities.to_torch import maybe_to_torch


class ResearchBoundary(RuntimeError):
    """A completed epoch boundary, not a failed or completed full-budget run."""
    def __init__(self, checkpoint, completed_epochs):
        super().__init__('Research boundary after {} epochs: {}'.format(completed_epochs, checkpoint))
        self.checkpoint = str(checkpoint)
        self.completed_epochs = int(completed_epochs)


def _torch_load(path):
    # New PyTorch defaults to weights_only, unlike the reference torch 1.11.
    try:
        return torch.load(str(path), map_location='cpu', weights_only=False)
    except TypeError:
        return torch.load(str(path), map_location='cpu')


def file_sha256(path):
    digest = hashlib.sha256()
    with open(path, 'rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def _atomic_json(path, payload):
    path = Path(path)
    temporary = path.with_name(path.name + '.tmp')
    temporary.write_text(json.dumps(payload, sort_keys=True, indent=2, allow_nan=False) + '\n')
    os.replace(str(temporary), str(path))


def _rng_state():
    return {'python': random.getstate(), 'numpy': np.random.get_state(),
            'torch': torch.get_rng_state(),
            'cuda': torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None}


def _restore_rng(state):
    random.setstate(state['python'])
    np.random.set_state(state['numpy'])
    torch.set_rng_state(state['torch'])
    if state.get('cuda') is not None and torch.cuda.is_available():
        torch.cuda.set_rng_state_all(state['cuda'])


@contextmanager
def isolated_aux_rng(seed):
    """Auxiliary dropout/provider work must not change the main random stream."""
    state = _rng_state()
    try:
        random.seed(int(seed))
        np.random.seed(int(seed) % (2 ** 32))
        torch.manual_seed(int(seed))
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(int(seed))
        yield
    finally:
        _restore_rng(state)


class UNETRPPCDSDTrainer(unetr_pp_trainer_lung):
    """Manifest-based UNETR++ with G0--G3 and a shared immutable candidate bank.

    Configure after construction and before initialize(). ``auxiliary_provider``
    implements prepare(trainer, global_step)->batch-or-None and optional
    state_dict()/load_state_dict(). It performs no optimizer work. Batch schema
    is documented by methods.cdsd.auxiliary.auxiliary_loss.
    """
    def __init__(self, *args, **kwargs):
        research = kwargs.pop('research_config', None)
        super().__init__(*args, **kwargs)
        self.research_config = {}
        self.projection = None
        self.auxiliary_provider = None
        self._pending_provider_state = None
        self.global_step = 0
        self.successful_steps = 0
        self.amp_skips = 0
        self.aux_counter = 0
        self.last_auxiliary = {}
        self._auxiliary_segmentation_loss = None
        if research is not None:
            self.configure_research(research)

    def configure_research(self, config, auxiliary_provider=None):
        config = copy.deepcopy(config)
        variant = config.get('variant', 'G0')
        if variant not in ('G0', 'G1', 'G2', 'G3'):
            raise ValueError('variant must be G0, G1, G2 or G3')
        split = config.get('split')
        if split is None or set(split) != {'train', 'val'}:
            raise ValueError('research split must have exactly train and val')
        for key in ('train', 'val'):
            if not split[key] or len(split[key]) != len(set(split[key])):
                raise ValueError('empty or duplicate research ' + key + ' split')
        if set(split['train']) & set(split['val']):
            raise ValueError('research train/val overlap')
        config.setdefault('seed', 42)
        config.setdefault('auxiliary_every', 4)
        config.setdefault('warmup_epochs', 200)
        config.setdefault('total_epochs', 1000)
        if int(config['total_epochs']) != 1000:
            raise ValueError('reference total_epochs must stay 1000; use stop_after_epochs for a bounded pilot')
        if int(config['auxiliary_every']) < 1:
            raise ValueError('auxiliary_every must be positive')
        config.setdefault('lambda_aux_seg', 0.25)
        config.setdefault('lambda_disc', 0.1)
        config.setdefault('lambda_keep', 0.1)
        config.setdefault('temperature', 0.1)
        config.setdefault('ramp_fraction', 0.1)
        self.research_config = config
        if auxiliary_provider is not None:
            self.attach_auxiliary_provider(auxiliary_provider)
        return self

    @property
    def method_enabled(self):
        return (self.research_config.get('enabled', True) and
                self.research_config.get('variant', 'G0') != 'G0')

    @property
    def warmup_steps(self):
        return int(self.research_config.get('warmup_steps',
                   int(self.research_config.get('warmup_epochs', 200)) * self.num_batches_per_epoch))

    def attach_auxiliary_provider(self, provider):
        self.auxiliary_provider = provider
        if self._pending_provider_state is not None:
            if not hasattr(provider, 'load_state_dict'):
                raise ValueError('auxiliary provider cannot restore its saved state')
            provider.load_state_dict(self._pending_provider_state)
            self._pending_provider_state = None
        return self

    def do_split(self):
        if not self.research_config:
            raise ValueError('configure_research(split=...) before initializing a research trainer')
        split = self.research_config['split']
        expected = set(split['train']) | set(split['val'])
        actual = set(self.dataset)
        if actual != expected:
            raise ValueError('prepared research cases differ: missing={} extra={}'.format(
                sorted(expected - actual), sorted(actual - expected)))
        self.dataset_tr = OrderedDict((key, self.dataset[key]) for key in sorted(split['train']))
        self.dataset_val = OrderedDict((key, self.dataset[key]) for key in sorted(split['val']))
        Path(self.output_folder).mkdir(parents=True, exist_ok=True)
        _atomic_json(Path(self.output_folder) / 'actual_split.json',
                     {'train': list(self.dataset_tr), 'val': list(self.dataset_val),
                      'patient_split_source': self.research_config.get('manifest')})

    def initialize_projection(self, channels=16):
        if self.projection is None:
            device = next(self.network.parameters()).device
            with isolated_aux_rng(int(self.research_config.get('seed', 42)) + 81791):
                self.projection = nn.Linear(3 * int(channels), 32, bias=False).to(device)
            # The author's poly LR explicitly updates parameter group 0.
            existing = {id(p) for group in self.optimizer.param_groups for p in group['params']}
            parameters = [p for p in self.projection.parameters() if id(p) not in existing]
            self.optimizer.param_groups[0]['params'].extend(parameters)
        return self.projection

    def aux_seg_loss_adapter(self, logits, target):
        """Author DiceCE/DS weights with explicit auxiliary-padding exclusion.

        Only this copied loss ignores -1. Main-batch augmentation/loss remains
        exactly upstream. DC_and_CE_loss mutates ignored target entries, so all
        auxiliary targets are cloned before calling it.
        """
        if self._auxiliary_segmentation_loss is None:
            self._auxiliary_segmentation_loss = copy.deepcopy(self.loss)
            for module in self._auxiliary_segmentation_loss.modules():
                if hasattr(module, 'ignore_label') and hasattr(module, 'ce'):
                    module.ignore_label = -1
                    module.ce.reduction = 'none'
        loss_function = self._auxiliary_segmentation_loss
        if isinstance(logits, (list, tuple)):
            targets = (list(target) if isinstance(target, (list, tuple)) else
                       [F.interpolate(target.float(), size=tuple(output.shape[2:]), mode='nearest')
                        if tuple(target.shape[2:]) != tuple(output.shape[2:]) else target
                        for output in logits])
            targets = [value.clone() for value in targets]
            if hasattr(loss_function, 'loss') and hasattr(loss_function, 'weight_factors'):
                weights = loss_function.weight_factors
                weights = [1.] * len(logits) if weights is None else weights
                total = logits[0].sum() * 0.0
                for output, truth, weight in zip(logits, targets, weights):
                    if weight and bool((truth != -1).any()):
                        total = total + weight * loss_function.loss(output, truth)
                return total
            return loss_function(logits, targets)
        target = target.clone()
        return loss_function(logits, target) if bool((target != -1).any()) else logits.sum() * 0.0

    def _prepare_auxiliary(self):
        provider = self.auxiliary_provider
        if provider is None:
            raise ValueError('enabled CDSD requires an auxiliary provider and frozen train catalog')
        if hasattr(provider, 'prepare'):
            return provider.prepare(self, self.global_step)
        return provider(self)

    def _auxiliary_ramp(self):
        steps = self.research_config.get('ramp_steps')
        if steps is None:
            steps = int(float(self.research_config.get('ramp_fraction', 0.1)) *
                        self.max_num_epochs * self.num_batches_per_epoch)
        return min(1.0, max(0.0, (self.global_step - self.warmup_steps) / max(1, int(steps))))

    def _log_auxiliary(self, stats):
        self.last_auxiliary = stats
        if self.output_folder is None:
            return
        path = Path(self.output_folder) / 'auxiliary_iterations.jsonl'
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open('a') as stream:
            stream.write(json.dumps(stats, sort_keys=True, allow_nan=False, default=str) + '\n')

    def run_iteration(self, data_generator, do_backprop=True, run_online_evaluation=False):
        # This direct delegation is essential: G0/disabled preserves main RNG,
        # architecture, augmentation, loss, clipping and optimizer behavior.
        active = self.method_enabled and self.global_step >= self.warmup_steps
        if not active or not do_backprop:
            before_scale = (self.amp_grad_scaler.get_scale() if self.fp16 and self.amp_grad_scaler else None)
            result = super().run_iteration(data_generator, do_backprop, run_online_evaluation)
            if do_backprop:
                self.global_step += 1
                skipped = before_scale is not None and self.amp_grad_scaler.get_scale() < before_scale
                self.amp_skips += int(skipped)
                self.successful_steps += int(not skipped)
            return result

        data_dict = next(data_generator)
        device = next(self.network.parameters()).device
        data = maybe_to_torch(data_dict['data']).to(device, non_blocking=True)
        target = maybe_to_torch(data_dict['target'])
        target = ([t.to(device, non_blocking=True) for t in target] if isinstance(target, (list, tuple))
                  else target.to(device, non_blocking=True))
        self.optimizer.zero_grad()
        scale_before = self.amp_grad_scaler.get_scale() if self.fp16 else None
        context = autocast() if self.fp16 else nullcontext()
        with context:
            output = self.network(data)
            loss = self.loss(output, target)
            if (self.global_step - self.warmup_steps) % int(self.research_config['auxiliary_every']) == 0:
                from methods.cdsd.auxiliary import auxiliary_loss
                self.initialize_projection()
                with isolated_aux_rng(int(self.research_config['seed']) + 9929 + 104729 * self.global_step):
                    auxiliary = self._prepare_auxiliary()
                    if auxiliary is not None:
                        auxiliary = dict(auxiliary)
                        auxiliary['data'] = torch.as_tensor(auxiliary['data'], device=device, dtype=data.dtype)
                        auxiliary['target'] = torch.as_tensor(auxiliary['target'], device=device, dtype=target[0].dtype if isinstance(target, (list, tuple)) else target.dtype)
                        weights = {'aux_seg': float(self.research_config['lambda_aux_seg']),
                                   'disc': float(self.research_config['lambda_disc']),
                                   'keep': float(self.research_config['lambda_keep'])}
                        aux_loss, diagnostics = auxiliary_loss(
                            self.network, self.network.decoder2, self.projection, auxiliary,
                            self.research_config['variant'], self.aux_seg_loss_adapter,
                            weights=weights, temperature=float(self.research_config['temperature']))
                        ramp = self._auxiliary_ramp()
                        loss = loss + ramp * aux_loss
                        stats = {'global_step': self.global_step, 'aux_counter': self.aux_counter,
                                 'variant': self.research_config['variant'], 'ramp': ramp,
                                 'pair_id': auxiliary.get('pair_id'), **diagnostics}
                    else:
                        high = output[0] if isinstance(output, (list, tuple)) else output
                        loss = loss + high.sum() * 0.0
                        stats = {'global_step': self.global_step, 'aux_counter': self.aux_counter,
                                 'variant': self.research_config['variant'], 'invalid': 'no_complete_gt'}
                self.aux_counter += 1
                self._log_auxiliary(stats)
        if not bool(torch.isfinite(loss).all()):
            raise FloatingPointError('nonfinite combined CDSD loss at step ' + str(self.global_step))
        parameters = list(self.network.parameters())
        if self.projection is not None:
            parameters += list(self.projection.parameters())
        if self.fp16:
            self.amp_grad_scaler.scale(loss).backward()
            self.amp_grad_scaler.unscale_(self.optimizer)
            torch.nn.utils.clip_grad_norm_(parameters, 12)
            self.amp_grad_scaler.step(self.optimizer)
            self.amp_grad_scaler.update()
            skipped = self.amp_grad_scaler.get_scale() < scale_before
        else:
            loss.backward()
            torch.nn.utils.clip_grad_norm_(parameters, 12)
            self.optimizer.step()
            skipped = False
        if run_online_evaluation:
            self.run_online_evaluation(output, target)
        self.global_step += 1
        self.successful_steps += int(not skipped)
        self.amp_skips += int(skipped)
        return loss.detach().cpu().numpy()

    def _research_state(self):
        provider_state = (self.auxiliary_provider.state_dict()
                          if self.auxiliary_provider is not None and hasattr(self.auxiliary_provider, 'state_dict') else None)
        phase = ('warmup' if self.global_step < self.warmup_steps else
                 ('warmup_boundary' if self.global_step == self.warmup_steps and self.projection is None else
                  ('auxiliary' if self.method_enabled else 'baseline')))
        return {'schema_version': 1, 'phase': phase, 'config': copy.deepcopy(self.research_config),
                'global_step': self.global_step, 'successful_steps': self.successful_steps,
                'amp_skips': self.amp_skips, 'aux_counter': self.aux_counter,
                'projection': ({key: value.detach().cpu() for key, value in self.projection.state_dict().items()}
                               if self.projection is not None else None),
                'auxiliary_provider': provider_state, 'rng': _rng_state(),
                'plans_sha256': file_sha256(self.plans_file) if self.plans_file and Path(self.plans_file).is_file() else None}

    def save_checkpoint(self, fname, save_optimizer=True):
        """Atomically replace one checkpoint carrying all resume-critical state."""
        fname = Path(fname)
        fname.parent.mkdir(parents=True, exist_ok=True)
        descriptor, temporary = tempfile.mkstemp(prefix='.' + fname.name + '.', dir=str(fname.parent))
        os.close(descriptor)
        temporary = Path(temporary)
        try:
            super().save_checkpoint(str(temporary), save_optimizer)
            payload = _torch_load(temporary)
            payload['cdsd_research'] = self._research_state()
            torch.save(payload, str(temporary))
            os.replace(str(temporary), str(fname))
            if Path(str(temporary) + '.pkl').exists():
                os.replace(str(temporary) + '.pkl', str(fname) + '.pkl')
            state = payload['cdsd_research']
            _atomic_json(str(fname) + '.research.json', {
                'schema_version': 1, 'checkpoint_sha256': file_sha256(fname),
                'global_step': state['global_step'], 'phase': state['phase'], 'aux_counter': state['aux_counter'],
                'variant': self.research_config.get('variant', 'G0'),
                'hashes': self.research_config.get('hashes', {}),
                'plans_sha256': state['plans_sha256'], 'embedded_state': 'cdsd_research'})
        finally:
            for leftover in (temporary, Path(str(temporary) + '.pkl')):
                if leftover.exists():
                    leftover.unlink()

    def load_checkpoint(self, fname, train=True, fork_from_warmup=False):
        payload = _torch_load(fname)
        state = payload.get('cdsd_research')
        if train and state is None:
            raise ValueError('research training restore requires embedded cdsd_research state')
        if not self.was_initialized:
            self.initialize(train)
        if state is not None and train:
            saved = state['config']
            if state.get('schema_version') != 1:
                raise ValueError('unsupported CDSD checkpoint schema')
            if saved.get('split') != self.research_config.get('split'):
                raise ValueError('checkpoint patient split changed')
            current_plans = file_sha256(self.plans_file) if self.plans_file and Path(self.plans_file).is_file() else None
            if state.get('plans_sha256') != current_plans:
                raise ValueError('checkpoint plans changed')
            if int(saved.get('seed', 42)) != int(self.research_config.get('seed', 42)):
                raise ValueError('checkpoint seed changed')
            if fork_from_warmup:
                if int(state['global_step']) != self.warmup_steps or state.get('projection') is not None:
                    raise ValueError('fork requires the exact common warmup boundary without a projection')
                saved_hashes = saved.get('hashes', {})
                for key, value in saved_hashes.items():
                    if key != 'catalog' and value != self.research_config.get('hashes', {}).get(key):
                        raise ValueError('warmup provenance changed: ' + key)
            else:
                if saved.get('variant', 'G0') != self.research_config.get('variant', 'G0'):
                    raise ValueError('checkpoint variant changed; use an explicit warmup fork')
                if saved.get('hashes', {}) != self.research_config.get('hashes', {}):
                    raise ValueError('checkpoint catalog/config provenance changed')
                # Apart from output/stop boundaries, loss and schedule must stay frozen.
                for key in ('enabled', 'auxiliary_every', 'warmup_epochs', 'total_epochs', 'lambda_aux_seg',
                            'lambda_disc', 'lambda_keep', 'temperature', 'ramp_fraction', 'warmup_steps', 'ramp_steps'):
                    if saved.get(key) != self.research_config.get(key):
                        raise ValueError('checkpoint setting changed: ' + key)
            if state.get('projection') is not None:
                self.initialize_projection()
        # If the saved optimizer includes the head, it exists before loading.
        # For a common warmup fork it has no head; add it only after restore.
        super().load_checkpoint_ram(payload, train)
        if state is not None and train:
            self.global_step = int(state['global_step'])
            self.successful_steps = int(state.get('successful_steps', self.global_step))
            self.amp_skips = int(state.get('amp_skips', 0))
            self.aux_counter = int(state['aux_counter'])
            if state.get('projection') is not None:
                self.projection.load_state_dict(state['projection'])
            if not fork_from_warmup:
                self._pending_provider_state = state.get('auxiliary_provider')
                if self.auxiliary_provider is not None and self._pending_provider_state is not None:
                    self.attach_auxiliary_provider(self.auxiliary_provider)
            _restore_rng(state['rng'])
            if fork_from_warmup and self.method_enabled:
                self.initialize_projection()
        return self

    def on_epoch_end(self):
        result = super().on_epoch_end()
        stop = self.research_config.get('stop_after_epochs')
        completed = self.epoch + 1
        if stop is not None and completed >= int(stop) and completed < self.max_num_epochs:
            name = ('model_warmup.model' if completed == int(self.research_config.get('warmup_epochs', 200))
                    else 'model_boundary.model')
            destination = Path(self.output_folder) / name
            self.save_checkpoint(str(destination))
            self.save_checkpoint(str(Path(self.output_folder) / 'model_latest.model'))
            # Raising avoids the upstream end-of-training path that decrements
            # epoch, writes model_final and removes latest after an early break.
            raise ResearchBoundary(destination, completed)
        return result

    def run_training(self):
        ds = self.network.do_ds
        try:
            return super().run_training()
        finally:
            self.network.do_ds = ds


def export_backbone_checkpoint(source, destination):
    """Export author-loadable weights/metadata without head optimizer state."""
    source, destination = Path(source), Path(destination)
    payload = _torch_load(source)
    if 'state_dict' not in payload:
        raise ValueError('not an UNETR++ checkpoint')
    output = {key: value for key, value in payload.items()
              if key not in ('cdsd_research', 'amp_grad_scaler')}
    output['optimizer_state_dict'] = None
    output['lr_scheduler_state_dict'] = None
    destination.parent.mkdir(parents=True, exist_ok=True)
    torch.save(output, str(destination))
    metadata = Path(str(source) + '.pkl')
    if metadata.is_file():
        with metadata.open('rb') as stream:
            info = pickle.load(stream)
        info['name'] = 'unetr_pp_trainer_lung'
        info['class'] = "<class 'unetr_pp.training.network_training.unetr_pp_trainer_lung.unetr_pp_trainer_lung'>"
        with Path(str(destination) + '.pkl').open('wb') as stream:
            pickle.dump(info, stream)
    _atomic_json(str(destination) + '.export.json', {
        'source_sha256': file_sha256(source), 'checkpoint_sha256': file_sha256(destination),
        'backbone_only': True, 'optimizer_removed': True})
    return destination
