"""Process-local auditing hooks around the unchanged upstream main()."""
import json
import os
import runpy
import sys
from collections import OrderedDict
from pathlib import Path

from common import MODEL_DIR, check_cases, fixed_split, require, sha256, write_json


def install_hooks(cls, output, mode, one_case):
    split = fixed_split()
    original_split, original_validate = cls.do_split, cls.validate
    original_initialize = cls.initialize

    def checked_split(self):
        require(self.fold == 0, 'only author fold_0 is supported')
        check_cases(self.dataset, split['train'] + split['val'], 'actual trainer dataset')
        original_split(self)
        actual = {'train': list(self.dataset_tr), 'val': list(self.dataset_val)}
        for group in ('train', 'val'):
            require(actual[group] == sorted(split[group]), 'trainer selected wrong ' + group + ' cases/order')
        write_json(output / 'actual_trainer_split.json', {'source_order': split, 'trainer_sorted_order': actual})

    def initialize(self, *args, **kwargs):
        result = original_initialize(self, *args, **kwargs)
        require(self.max_num_epochs == 1000 and self.initial_lr == 0.01, 'unexpected training budget or learning rate')
        require(list(self.patch_size) == [32, 192, 192], 'effective patch mismatch')
        if self.dataset_val is None:
            self.load_dataset(); self.do_split()
        effective = {'plans': self.plans, 'batch_size': self.batch_size, 'patch_size': self.patch_size,
                     'max_num_epochs': self.max_num_epochs, 'initial_lr': self.initial_lr,
                     'optimizer': type(self.optimizer).__name__, 'optimizer_defaults': self.optimizer.defaults,
                     'fp16': self.fp16, 'num_batches_per_epoch': self.num_batches_per_epoch,
                     'num_val_batches_per_epoch': self.num_val_batches_per_epoch,
                     'save_every': self.save_every, 'data_augmentation': self.data_aug_params,
                     'fold': self.fold}
        require(effective['optimizer'] == 'SGD', 'expected author SGD')
        write_json(output / 'effective_configuration.json', effective)
        return result

    def validate(self, *args, **kwargs):
        # Author main() validates the in-memory network after training. Explicitly
        # reload the final saved checkpoint for the requested final-weight report.
        if mode == 'train':
            self.load_final_checkpoint(train=False)
        if self.dataset_val is None:
            self.load_dataset(); self.do_split()
        require(list(self.dataset_val) == sorted(split['val']), 'validation set changed before inference')
        if one_case:
            self.dataset_val = OrderedDict([(one_case, self.dataset_val[one_case])])
            kwargs['run_postprocessing_on_folds'] = False
        write_json(output / 'inference_cases.json', {'cases': list(self.dataset_val), 'smoke_only': bool(one_case),
                   'postprocessing_rule_selection_cases': [] if one_case else list(self.dataset_val),
                   'note': 'Official full-fold postprocessing selects rules using these validation labels.'})
        checkpoint = Path(self.output_folder) / 'model_final_checkpoint.model'
        write_json(output / 'evaluated_checkpoint.json', {'path': str(checkpoint.resolve()), 'sha256': sha256(checkpoint)})
        return original_validate(self, *args, **kwargs)

    cls.do_split, cls.initialize, cls.validate = checked_split, initialize, validate


def main():
    config = json.loads(Path(sys.argv[1]).read_text())
    output = Path(config['output'])
    sys.path.insert(0, config['upstream'])
    import torch
    require(torch.__version__.split('+')[0] == '1.11.0', 'use reference torch 1.11.0 environment')
    require(torch.cuda.is_available(), 'CUDA GPU unavailable; use server environment')
    from unetr_pp.training.network_training.unetr_pp_trainer_lung import unetr_pp_trainer_lung
    install_hooks(unetr_pp_trainer_lung, output, config['command'], config.get('one_case'))
    write_json(output / 'hardware.json', {'torch': torch.__version__, 'cuda_runtime': torch.version.cuda,
               'gpu': torch.cuda.get_device_name(0), 'cuda_visible_devices': os.environ.get('CUDA_VISIBLE_DEVICES')})
    sys.argv = [str(Path(config['upstream']) / 'unetr_pp/run/run_training.py'),
                '3d_fullres', 'unetr_pp_trainer_lung', '6', '0']
    if config['command'] == 'eval':
        sys.argv += ['-val']
    if config.get('resume'):
        sys.argv += ['-c']
    runpy.run_path(sys.argv[0], run_name='__main__')


if __name__ == '__main__':
    main()
