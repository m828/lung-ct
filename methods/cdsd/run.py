#!/usr/bin/env python3
"""Independent UNETR++ research workflow: python -m methods.cdsd.run --help."""
import argparse
import contextlib
import os
import random
import subprocess
import sys
import time
from pathlib import Path

from .io import (audit_manifest, digest, load_manifest, object_hash, read_json,
                 require, source_split, write_json)

REPO = Path(__file__).resolve().parents[2]


def cli():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='command', required=True)
    p = commands.add_parser('audit'); p.add_argument('--manifest', type=Path, required=True); p.add_argument('--output', type=Path, required=True)
    p = commands.add_parser('prepare')
    p.add_argument('--manifest', type=Path, required=True); p.add_argument('--upstream', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True); p.add_argument('--threads', type=int, default=4)
    for name in ('warmup', 'mine', 'train', 'evaluate'):
        p = commands.add_parser(name)
        p.add_argument('--upstream', type=Path, required=True); p.add_argument('--prepared', type=Path, required=True)
        p.add_argument('--output', type=Path, required=True)
        p.add_argument('--device', choices=('cuda', 'cpu'), default='cuda'); p.add_argument('--gpu', default='0')
        if name in ('warmup', 'train'):
            p.add_argument('--config', type=Path, default=REPO / 'configs/cdsd_pm.json')
            p.add_argument('--seed', type=int, default=42)
            p.add_argument('--resume', type=Path)
            if name == 'warmup':
                p.add_argument('--epochs', type=int, default=200, help='common boundary; LR schedule remains 1000 epochs')
            else:
                p.add_argument('--group', choices=('G0', 'G1', 'G2', 'G3'), required=True)
                p.add_argument('--warmup', type=Path, required=True)
                p.add_argument('--catalog', type=Path)
                p.add_argument('--stop-after-epochs', type=int, help='absolute epoch pilot boundary; no false final model')
        else:
            p.add_argument('--checkpoint', type=Path, required=True)
        if name == 'evaluate':
            p.add_argument('--manifest', type=Path, required=True)
            p.add_argument('--split', choices=('train', 'val', 'test', 'target'), default='val')
    p = commands.add_parser('export')
    p.add_argument('--checkpoint', type=Path, required=True); p.add_argument('--output', type=Path, required=True)
    p.add_argument('--upstream', type=Path, required=True); p.add_argument('--prepared', type=Path, required=True)
    return parser


def method_config(path):
    config = read_json(path)
    require(config['single_scale'] and not config['ema'] and not config['feature_memory'], 'this implementation is single-scale without EMA/feature Memory')
    for key, value in {'projection_dim': 32, 'ranking': 'core_only', 'relative_radius_min_mm': 3.0,
                       'fixed_ring_mm': [2.0, 5.0], 'guard_mm': 5.0, 'volume_ratio': [0.5, 2.0]}.items():
        require(config.get(key) == value, 'unsupported change to frozen protocol: ' + key)
    return config


def seed_all(seed):
    import numpy as np
    import torch
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    if torch.cuda.is_available(): torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = False; torch.backends.cudnn.benchmark = True


def setup(args):
    os.environ['CUDA_VISIBLE_DEVICES'] = args.gpu if args.device == 'cuda' else ''
    from .preparation import configure_upstream, load_prepared
    index = load_prepared(args.prepared, verify_data=args.command != 'evaluate')
    configure_upstream(args.upstream, args.prepared, args.output)
    import torch
    require(torch.__version__.split('+')[0] == '1.11.0', 'use the pinned torch 1.11 environment')
    require(args.device == 'cpu' or torch.cuda.is_available(), 'CUDA unavailable')
    return index


def create_trainer(index, output, config=None, training=False):
    from .trainer import UNETRPPCDSDTrainer
    from unetr_pp.training.network_training.unetr_pp_trainer_lung import unetr_pp_trainer_lung
    with Path(index['plans_path']).open('rb') as stream:
        import pickle
        plans = pickle.load(stream)
    cls = UNETRPPCDSDTrainer if config is not None else unetr_pp_trainer_lung
    kwargs = {'output_folder': str(output), 'dataset_directory': index['task_dir'],
              'batch_dice': len(plans['plans_per_stage']) > 1, 'stage': index['stage'],
              'unpack_data': True, 'deterministic': False, 'fp16': False}
    if config is not None: kwargs['research_config'] = config
    trainer = cls(index['plans_path'], 0, **kwargs)
    seed_all(config.get('seed', 42) if config else 42)
    trainer.initialize(training)
    return trainer


class Tee:
    def __init__(self, *streams): self.streams = streams
    def write(self, value):
        for stream in self.streams: stream.write(value); stream.flush()
        return len(value)
    def flush(self):
        for stream in self.streams: stream.flush()


def launch_training(args, index):
    from .catalog import CatalogProvider
    from .trainer import ResearchBoundary, _torch_load
    base = method_config(args.config)
    hashes = {'plans': index['plans_sha256'], 'split': index['split_sha256'],
              'prepared_index': digest(args.prepared / 'index.json'), 'method_config': object_hash(base)}
    config = dict(base, variant='G0' if args.command == 'warmup' else args.group,
                  split=index['split'], seed=args.seed, manifest=str(args.prepared / 'manifest.json'),
                  hashes=hashes)
    if args.command == 'warmup':
        require(0 < args.epochs < 1000, 'warmup boundary must be between 1 and 999 epochs')
        config.update(warmup_epochs=args.epochs, stop_after_epochs=args.epochs)
    else:
        warm = _torch_load(args.warmup).get('cdsd_research')
        require(warm is not None, 'warmup must be a research checkpoint')
        config['warmup_epochs'] = warm['config']['warmup_epochs']
        config['stop_after_epochs'] = args.stop_after_epochs
        require(args.stop_after_epochs is None or config['warmup_epochs'] < args.stop_after_epochs < 1000,
                'pilot boundary must follow warmup and be below 1000')
        if args.group != 'G0':
            require(args.catalog and args.catalog.is_file(), 'G1/G2/G3 require the common frozen catalog')
            catalog = read_json(args.catalog)
            require(catalog['warmup_sha256'] == digest(args.warmup), 'catalog mined from a different warmup checkpoint')
            hashes['catalog'] = digest(args.catalog)
    trainer = create_trainer(index, args.output, config, training=True)
    if config['variant'] != 'G0':
        trainer.attach_auxiliary_provider(CatalogProvider(args.catalog, index, args.seed + 17011,
                                                        max_points=int(base['max_points'])))
    if args.resume:
        trainer.load_checkpoint(args.resume, train=True)
    elif args.command == 'train':
        trainer.load_checkpoint(args.warmup, train=True, fork_from_warmup=True)
    check_training_boundary(trainer, config)
    write_json(args.output / 'configuration.json', config)
    write_json(args.output / 'actual_plans.json', trainer.plans)
    write_json(args.output / 'effective.json', {
        'max_epochs': trainer.max_num_epochs, 'batches_per_epoch': trainer.num_batches_per_epoch,
        'patch': trainer.patch_size, 'batch_size': trainer.batch_size, 'initial_lr': trainer.initial_lr,
        'optimizer': type(trainer.optimizer).__name__, 'fp16': trainer.fp16,
        'feature': 'decoder2 before out1', 'feature_grid': 'full-resolution auxiliary crop',
        'pure_network_class': type(trainer.network).__name__})
    try:
        trainer.run_training()
        checkpoint = Path(trainer.output_folder) / 'model_final_checkpoint.model'
        require(checkpoint.exists(), 'full run did not write final checkpoint')
        return {'status': 'completed', 'checkpoint': str(checkpoint), 'global_step': trainer.global_step}
    except ResearchBoundary as boundary:
        return {'status': 'warmup_completed' if args.command == 'warmup' else 'pilot_completed',
                'checkpoint': boundary.checkpoint, 'completed_epochs': boundary.completed_epochs,
                'global_step': trainer.global_step}


def validate_evaluation_rows(rows, index, split):
    require(rows, 'requested evaluation split is empty')
    source_patients = {r['patient_id'] for r in index['cases'].values()}
    source_images = {r['image'] for r in index['cases'].values()}
    if split in ('target', 'test'):
        for row in rows:
            require(row['patient_id'] not in source_patients and row['image'] not in source_images and
                    row['case_id'] not in index['cases'], 'held-out evaluation overlaps source patients/images')
    elif split in ('train', 'val'):
        require({r['case_id'] for r in rows} == set(index['split'][split]), 'source evaluation cases differ from frozen split')
        for row in rows:
            original = index['cases'][row['case_id']]
            require(all(row.get(k) == original.get(k) for k in ('patient_id', 'image', 'label')), 'source evaluation manifest changed')


def check_training_boundary(trainer, config):
    boundary = config.get('stop_after_epochs') or 1000
    require(trainer.epoch < int(boundary), 'checkpoint already reached requested epoch boundary; evaluate/export or choose a later pilot boundary')


def run_stage(args, index):
    if args.command in ('warmup', 'train'):
        return launch_training(args, index)
    if args.command == 'mine':
        from .trainer import _torch_load
        state = _torch_load(args.checkpoint).get('cdsd_research')
        require(state is not None and state['config'].get('variant') == 'G0', 'mining requires common G0 warmup research checkpoint')
        require(state['projection'] is None and state['global_step'] == int(state['config']['warmup_epochs']) * 250,
                'mining checkpoint is not the exact common warmup boundary')
        require(state['config']['split'] == index['split'] and state['plans_sha256'] == index['plans_sha256'], 'warmup source split/plans mismatch')
        for key, value in {'split': index['split_sha256'], 'plans': index['plans_sha256'],
                           'prepared_index': digest(args.prepared / 'index.json')}.items():
            require(state['config']['hashes'].get(key) == value, 'warmup source provenance mismatch: ' + key)
    trainer = create_trainer(index, args.output / 'inference_model', training=False)
    trainer.load_checkpoint(str(args.checkpoint), train=False)
    if args.command == 'mine':
        from .catalog import mine_catalog
        # mine_catalog owns its own new directory, a child of the run audit root.
        mine_catalog(trainer, index, args.checkpoint, args.output / 'frozen')
        return {'status': 'completed', 'catalog': str(args.output / 'frozen/catalog.json')}
    from .inference import evaluate_predictions, predict_case
    rows = [r for r in load_manifest(args.manifest, require_source=False) if r['split'] == args.split]
    validate_evaluation_rows(rows, index, args.split)
    for row in rows:
        predict_case(trainer, row['image'], args.output / 'predictions' / (row['case_id'] + '.nii.gz'))
    evaluate_predictions(rows, args.output / 'predictions', args.output / 'metrics.json')
    return {'status': 'completed', 'count': len(rows), 'metrics': str(args.output / 'metrics.json')}


def main():
    args = cli().parse_args()
    for key, value in vars(args).items():
        if isinstance(value, Path): setattr(args, key, value.expanduser().resolve())
    try:
        if args.command == 'audit':
            rows = load_manifest(args.manifest)
            require(args.output != args.manifest and all(str(args.output) not in (r.get('image'), r.get('label')) for r in rows), 'audit output overlaps input')
            write_json(args.output, audit_manifest(rows)); return 0
        if args.command == 'prepare':
            from .preparation import prepare
            prepare(args.manifest, args.upstream, args.output, args.threads); return 0
        if args.command == 'export':
            require(args.output.name == 'model_final_checkpoint.model' and args.output.parent.name == 'fold_0', 'export output must end in fold_0/model_final_checkpoint.model')
            model_root = args.output.parent.parent
            for protected in (args.prepared, args.upstream):
                require(model_root != protected and protected not in model_root.parents and model_root not in protected.parents, 'export overlaps source/prepared tree')
            from .preparation import configure_upstream, load_prepared
            index = load_prepared(args.prepared, verify_data=False)
            configure_upstream(args.upstream, args.prepared, args.output.parent)
            from .trainer import export_backbone_checkpoint
            require(not args.output.exists(), 'export output already exists')
            export_backbone_checkpoint(args.checkpoint, args.output)
            import pickle, shutil
            model_root = args.output.parent.parent
            if (model_root / 'plans.pkl').exists():
                require(digest(model_root / 'plans.pkl') == index['plans_sha256'], 'existing export plans differ')
            shutil.copy2(index['plans_path'], model_root / 'plans.pkl')
            metadata = Path(str(args.output) + '.pkl')
            require(metadata.is_file(), 'checkpoint is missing official trainer metadata')
            with metadata.open('rb') as stream: info = pickle.load(stream)
            init = list(info['init']); init[0] = str(model_root / 'plans.pkl')
            init[2] = str(model_root); init[3] = None
            info['init'] = tuple(init)
            with metadata.open('wb') as stream: pickle.dump(info, stream)
            return 0
        # Audit roots cannot be placed inside immutable prepared/upstream trees.
        for root in (args.prepared, args.upstream):
            require(args.output != root and root not in args.output.parents and args.output not in root.parents,
                    'output overlaps prepared/upstream tree')
        require(not args.output.exists() or getattr(args, 'resume', None), 'output exists; use a new directory or --resume')
        args.output.mkdir(parents=True, exist_ok=True)
        lock = args.output / '.running'
        fd = os.open(str(lock), os.O_CREAT | os.O_EXCL | os.O_WRONLY); os.close(fd)
        record = {'command': vars(args), 'started_utc': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()), 'status': 'running'}
        if (args.output / 'run.json').exists():
            write_json(args.output / ('run_previous_' + str(time.time_ns()) + '.json'), read_json(args.output / 'run.json'))
        write_json(args.output / 'run.json', record)
        try:
            with (args.output / 'console.log').open('a') as stream, contextlib.redirect_stdout(Tee(sys.stdout, stream)), contextlib.redirect_stderr(Tee(sys.stderr, stream)):
                index = setup(args)
                freeze = subprocess.check_output([sys.executable, '-m', 'pip', 'freeze'], text=True)
                (args.output / 'environment.txt').write_text(freeze)
                record.update(run_stage(args, index))
        except BaseException as error:
            record.update(status='failed', error=str(error)); raise
        finally:
            record['finished_utc'] = time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())
            write_json(args.output / 'run.json', record); lock.unlink()
        return 0
    except (ValueError, OSError, KeyError) as error:
        print('ERROR:', error, file=sys.stderr); return 2


if __name__ == '__main__':
    sys.exit(main())
