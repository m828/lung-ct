#!/usr/bin/env python3
"""Server CLI. --help and split extraction work without GPU packages."""
import argparse
import json
import os
import platform
import subprocess
import sys
import time
from pathlib import Path

from common import (COMMIT, HERE, MODEL_DIR, TASK, check_upstream, extract_split,
                    fixed_split, require, sha256, write_json)

DEFAULT_RAW = '/workspace/lung_segmentation_data/MSD/Task06_Lung'


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    subs = p.add_subparsers(dest='command', required=True)
    s = subs.add_parser('split', help='extract and verify author lists from pinned source')
    s.add_argument('--upstream', required=True, type=Path)
    s.add_argument('--output', type=Path)
    s = subs.add_parser('check-data', help='read-only raw and optional preprocessed audit')
    s.add_argument('--raw-data', type=Path, default=Path(DEFAULT_RAW))
    s.add_argument('--preprocessed', type=Path)
    s.add_argument('--output', type=Path, required=True)
    s = subs.add_parser('preprocess', help='fallback: public raw data -> isolated upstream v21 preprocessing')
    s.add_argument('--upstream', type=Path, required=True)
    s.add_argument('--raw-data', type=Path, default=Path(DEFAULT_RAW))
    s.add_argument('--work', type=Path, required=True)
    s.add_argument('--preprocessed', type=Path, required=True)
    s.add_argument('--threads', type=int, default=4)
    s.add_argument('--adapt-fullres-patch', action='store_true', help='fallback only: explicitly adapt a second fullres stage to the fixed lung-network patch; records plans before/after')
    for command in ('eval', 'train'):
        s = subs.add_parser(command)
        s.add_argument('--upstream', type=Path, required=True)
        s.add_argument('--raw-data', type=Path, default=Path(DEFAULT_RAW))
        s.add_argument('--preprocessed', type=Path, required=True, help='parent of Task006_Lung (not task itself)')
        s.add_argument('--output', type=Path, required=True, help='isolated RESULTS_FOLDER and audit directory')
        s.add_argument('--gpu', default='0', help='CUDA_VISIBLE_DEVICES, e.g. 0')
        s.add_argument('--preprocessing-source', required=True, help='asset URL/archive SHA or raw fallback provenance path')
        if command == 'eval':
            s.add_argument('--weights', type=Path, required=True)
            s.add_argument('--weight-source', choices=['author', 'retrained'], required=True)
            s.add_argument('--weight-source-uri', required=True)
            s.add_argument('--one-case', choices=fixed_split()['val'], help='smoke only; disables postprocessing selection')
        else:
            s.add_argument('--resume', action='store_true')
    s = subs.add_parser('metrics', help='export fixed 13-case Dice and HD95')
    s.add_argument('--predictions', type=Path, required=True)
    s.add_argument('--labels', type=Path, required=True)
    s.add_argument('--output', type=Path, required=True)
    s.add_argument('--source', choices=['author', 'retrained'], required=True)
    s.add_argument('--postprocessing-record', type=Path, help='inference_cases.json from the corresponding run')
    return p


def logged(command, log, env=None, cwd=None):
    with Path(log).open('a') as stream:
        stream.write('\nCOMMAND ' + json.dumps([str(x) for x in command]) + '\n'); stream.flush()
        process = subprocess.Popen([str(x) for x in command], stdout=subprocess.PIPE,
                                   stderr=subprocess.STDOUT, text=True, bufsize=1, env=env, cwd=cwd)
        for line in process.stdout:
            print(line, end='', flush=True); stream.write(line); stream.flush()
        require(process.wait() == 0, 'subprocess failed; see ' + str(log))


def environment(upstream, preprocessed, results, raw_base):
    env = os.environ.copy()
    env.update(PYTHONPATH=str(upstream), unetr_pp_preprocessed=str(preprocessed),
               RESULTS_FOLDER=str(results), unetr_pp_raw_data_base=str(raw_base), PYTHONUNBUFFERED='1', PYTHONHASHSEED='42')
    return env


def safe_output(output, protected):
    output = output.resolve()
    for path in protected:
        path = Path(path).resolve()
        require(output != path and path not in output.parents and output not in path.parents,
                'output must be disjoint from source/raw/preprocessed paths: ' + str(path))


def preprocess(args):
    from data import adapt_fallback_plans, pp_audit, raw_audit, stage_raw
    identity = check_upstream(args.upstream)
    safe_output(args.work, [args.raw_data, args.upstream, args.preprocessed])
    safe_output(args.preprocessed, [args.raw_data, args.upstream])
    require(args.threads > 0, 'threads must be positive')
    require(not args.work.exists(), '--work must be a new directory')
    require(not (args.preprocessed / TASK).exists(), 'target preprocessed task already exists')
    audit = raw_audit(args.raw_data)
    args.work.mkdir(parents=True)
    write_json(args.work / 'raw_audit.json', audit)
    staged = args.work / 'raw_base/unetr_pp_raw_data' / TASK
    stage_raw(args.raw_data, staged)
    env = environment(args.upstream, args.preprocessed, args.work / 'unused_results', args.work / 'raw_base')
    command = [sys.executable, args.upstream / 'unetr_pp/experiment_planning/nnFormer_plan_and_preprocess.py',
               '-t', '6', '-pl3d', 'ExperimentPlanner3D_v21', '-pl2d', 'None',
               '-tl', str(args.threads), '-tf', str(args.threads), '--verify_dataset_integrity']
    provenance = dict(identity, source='original public MSD; recomputed upstream v21 plans',
                      original_raw_data=str(args.raw_data), command=[str(x) for x in command],
                      difference_from_author_package='not established; regenerated from all 63 labeled cases, as upstream planner does',
                      blind_imagesTs='preserved in source; excluded from derived dataset')
    write_json(args.work / 'preprocessing_provenance.json', provenance)
    logged(command, args.work / 'preprocess.log', env, args.upstream)
    adaptation = adapt_fallback_plans(args.preprocessed, args.work, args.adapt_fullres_patch)
    provenance['fullres_patch_adaptation'] = adaptation
    write_json(args.work / 'preprocessing_provenance.json', provenance)
    report = pp_audit(args.preprocessed, args.raw_data)
    write_json(args.work / 'preprocessed_audit.json', report)
    provenance.update(plans_sha256=report['plans_sha256'], plans=report['plans'], status='completed')
    write_json(args.work / 'preprocessing_provenance.json', provenance)


def execute(args):
    from data import pp_audit, raw_audit
    from metrics import export_metrics
    identity = check_upstream(args.upstream)
    safe_output(args.output, [args.raw_data, args.preprocessed, args.upstream])
    resume = getattr(args, 'resume', False)
    if resume:
        require((args.output / 'run.json').is_file(), 'resume requires previous run.json')
        previous = json.loads((args.output / 'run.json').read_text())
        require(previous['command'] == 'train', 'cannot resume an evaluation run')
        for key in ('upstream', 'raw_data', 'preprocessed', 'preprocessing_source'):
            require(previous[key] == str(getattr(args, key)), 'resume changed ' + key)
        require(not (args.output / MODEL_DIR / 'model_final_checkpoint.model').exists(), 'training already finished; use eval')
    else:
        require(not args.output.exists(), 'output exists; choose a new directory (or train --resume)')
    if args.command == 'eval':
        require(args.weights.is_file() and args.weights.name == 'model_final_checkpoint.model', 'weights must be an existing model_final_checkpoint.model')
    # Fail on wrong or unreadable cases BEFORE importing CUDA/model code.
    print('Auditing 63 raw labeled pairs and preprocessed volumes...', flush=True)
    raw_report = raw_audit(args.raw_data)
    pp_report = pp_audit(args.preprocessed, args.raw_data)
    if resume:
        old_pp = json.loads((args.output / 'preprocessed_audit.json').read_text())
        require(old_pp == json.loads(json.dumps(pp_report, default=lambda x: x.tolist())), 'preprocessed data/plans changed since training started')
    args.output.mkdir(parents=True, exist_ok=True)
    lock = args.output / '.running'
    fd = os.open(str(lock), os.O_CREAT | os.O_EXCL | os.O_WRONLY); os.close(fd)
    record = dict(vars(args), **identity, python=sys.version, platform=platform.platform(),
                  started_utc=time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()), status='running')
    record['source'] = getattr(args, 'weight_source', 'retrained')
    if args.command == 'eval':
        record['weights_sha256'] = sha256(args.weights)
        destination = args.output / MODEL_DIR / 'model_final_checkpoint.model'
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.symlink_to(args.weights)
    if resume:
        write_json(args.output / ('run_before_resume_' + str(time.time_ns()) + '.json'), previous)
    write_json(args.output / 'run.json', record)
    write_json(args.output / 'raw_audit.json', raw_report)
    write_json(args.output / 'preprocessed_audit.json', pp_report)
    env = environment(args.upstream, args.preprocessed, args.output, args.output / 'raw_base_unused')
    env['CUDA_VISIBLE_DEVICES'] = args.gpu
    try:
        logged([sys.executable, '-m', 'pip', 'freeze'], args.output / 'environment.txt')
        logged([sys.executable, HERE / 'worker.py', args.output / 'run.json'], args.output / 'console.log', env, args.upstream)
        cases = [args.one_case] if getattr(args, 'one_case', None) else fixed_split()['val']
        fold = args.output / MODEL_DIR
        pp = json.loads((args.output / 'inference_cases.json').read_text())
        variants = ['validation_raw'] if getattr(args, 'one_case', None) else ['validation_raw', 'validation_raw_postprocessed']
        for variant in variants:
            export_metrics(fold / variant, args.raw_data / 'labelsTr', args.output / 'metrics' / variant,
                           record['source'], cases, pp if variant.endswith('_postprocessed') else None)
        require((fold / 'validation_raw/summary.json').exists(), 'official evaluation summary missing')
        if len(cases) == 13:
            require((fold / 'postprocessing.json').exists(), 'official postprocessing rule record missing')
        record['evaluated_checkpoint'] = json.loads((args.output / 'evaluated_checkpoint.json').read_text())
        record['status'] = 'completed'
    except BaseException as exc:
        record.update(status='failed', error=str(exc)); raise
    finally:
        record['finished_utc'] = time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())
        write_json(args.output / 'run.json', record)
        lock.unlink()


def main():
    args = parser().parse_args()
    # Canonicalize paths before recording/resuming or passing across cwd boundaries.
    for name, value in vars(args).items():
        if isinstance(value, Path):
            setattr(args, name, value.expanduser().resolve())
    try:
        if args.command == 'split':
            check_upstream(args.upstream)
            split = extract_split(args.upstream)
            if args.output:
                write_json(args.output, split)
            print(json.dumps({'train': len(split['train']), 'val': len(split['val']), 'sha256_verified': True}))
        elif args.command == 'check-data':
            from data import raw_audit, pp_audit
            safe_output(args.output, [args.raw_data] + ([args.preprocessed] if args.preprocessed else []))
            report = {'raw': raw_audit(args.raw_data)}
            if args.preprocessed:
                report['preprocessed'] = pp_audit(args.preprocessed, args.raw_data)
            write_json(args.output, report); print('Data checks passed: 63 labeled cases')
        elif args.command == 'preprocess':
            preprocess(args)
        elif args.command in ('eval', 'train'):
            execute(args)
        elif args.command == 'metrics':
            from metrics import export_metrics
            safe_output(args.output, [args.predictions, args.labels])
            record = json.loads(args.postprocessing_record.read_text()) if args.postprocessing_record else None
            print(json.dumps(export_metrics(args.predictions, args.labels, args.output, args.source, postprocessing=record), indent=2))
    except (ValueError, OSError, KeyError) as exc:
        print('ERROR: ' + str(exc), file=sys.stderr)
        return 2
    return 0


if __name__ == '__main__':
    sys.exit(main())
