"""Frozen training-only mining and deterministic shared G1/G2/G3 inputs."""
import pickle
from pathlib import Path

import numpy as np

from .components import (Component, calibrate_relative_radius, extract_components,
                         pair_supports, select_pairs)
from .geometry import CropTrace, GeometryTrace, extract_crop, make_crop_trace
from .io import digest, object_hash, read_json, require, write_json


def mine_catalog(trainer, index, checkpoint, output):
    import SimpleITK as sitk
    import torch
    from .auxiliary import FeatureCapture
    from .inference import predict_case
    from .losses import sample_features_world
    output = Path(output).resolve()
    require(not output.exists(), 'catalog output must be new')
    output.mkdir(parents=True); (output / 'masks').mkdir(); (output / 'predictions').mkdir()
    train_cases = sorted(index['split']['train'])
    cases = {}; candidate_sizes = []
    for case in train_cases:
        row = index['cases'][case]
        require(row['split'] == 'train', 'mining tried to read nontrain case')
        geom = GeometryTrace.from_dict(row['geometry'])
        probability = predict_case(trainer, row['image'], output / 'predictions' / (case + '.nii.gz'),
                                   output / 'predictions' / (case + '.npz'))
        gt = sitk.GetArrayFromImage(sitk.ReadImage(row['label']))
        result = extract_components(probability, gt, geom, case)
        masks = output / 'masks' / (case + '.npz')
        np.savez_compressed(masks, gt=result['gt_labels'], fp=result['prediction_labels'])
        candidate_sizes.extend(component.bbox_max_mm for component in result['positives'] + result['negatives'])
        cases[case] = dict(row, masks_file=str(masks), masks_sha256=digest(masks),
                           positives=[c.record() for c in result['positives']],
                           negatives=[c.record() for c in result['negatives']],
                           component_rejections=result['rejections'])
    require(candidate_sizes, 'training catalog has no GT components')
    c = float(5.0 / np.median(candidate_sizes))
    pairs = []
    rejections = [dict(case_id=case, **record) for case in train_cases for record in cases[case]['component_rejections']]
    for case in train_cases:
        row = index['cases'][case]
        geometry = GeometryTrace.from_dict(row['geometry'])
        with np.load(cases[case]['masks_file'], allow_pickle=False) as archive:
            gt_labels, fp_labels = archive['gt'], archive['fp']
        gt = gt_labels > 0
        positives = [Component(case, record['component_id'], np.argwhere(gt_labels == _number(record['component_id'])), geometry, 'gt')
                     for record in cases[case]['positives']]
        negatives = [Component(case, record['component_id'], np.argwhere(fp_labels == _number(record['component_id'])), geometry, 'fp',
                               record['mean_probability'], record['min_gt_distance_mm']) for record in cases[case]['negatives']]
        with np.load(row['data_file'], allow_pickle=False) as archive:
            data = archive['data'][0:1].astype(np.float32)
        def core_descriptor(component, crop):
            patch, _ = extract_crop(data, crop, 0.)
            tensor = torch.from_numpy(patch[None]).to(next(trainer.network.parameters()).device)
            with torch.no_grad(), FeatureCapture(trainer.network.decoder2) as capture:
                trainer.network(tensor)
                feature = capture.feature[0]
                return sample_features_world(feature, component.points_world, crop.affine).mean(dim=0).cpu().numpy()
        selected = select_pairs(positives, negatives, gt, geometry,
                                tuple(trainer.patch_size), c, core_descriptor)
        pairs.extend(selected['pairs'])
        rejections.extend(dict(case_id=case, **r) for r in selected['rejections'])
    catalog = {'schema_version': 1, 'source_split': 'train', 'train_cases': train_cases,
               'split_sha256': index['split_sha256'], 'plans_sha256': index['plans_sha256'],
               'warmup_sha256': digest(checkpoint), 'c': c, 'patch_shape': list(trainer.patch_size),
               'ranking': 'frozen core-only cosine + 0.25 mean foreground probability; common validity FIRST',
               'probability_storage': 'official exporter native-crop float16, reconstructed to native float32',
               'cases': cases, 'pairs': pairs, 'rejections': rejections,
               'num_pairs': len(pairs), 'num_gt_components': sum(len(c['positives']) for c in cases.values())}
    write_json(output / 'catalog.json', catalog)
    print('Frozen catalog:', len(pairs), 'pairs; invalid/no-negative cases use GT-only fallback')
    return catalog


def _number(component_id):
    return int(component_id.rsplit(':', 1)[1][1:])


class CatalogProvider:
    """Independent RNG/sequence; group selection NEVER affects crop or CT views."""
    def __init__(self, catalog_path, index, seed=42, max_points=512):
        self.path = Path(catalog_path).resolve()
        self.catalog = read_json(self.path)
        self.catalog_sha256 = digest(self.path)
        require(self.catalog['source_split'] == 'train', 'catalog must come from source train')
        require(self.catalog['split_sha256'] == index['split_sha256'], 'catalog split mismatch')
        require(self.catalog['plans_sha256'] == index['plans_sha256'], 'catalog plans mismatch')
        require(self.catalog['train_cases'] == sorted(index['split']['train']), 'catalog contains nontrain/missing cases')
        expected = set(index['split']['train'])
        require(set(self.catalog['cases']) == expected, 'catalog case table differs from source train')
        allowed_gt, allowed_fp = set(), set()
        for case, row in self.catalog['cases'].items():
            current = index['cases'][case]
            require(current['split'] == 'train', 'catalog case is not source train')
            for field in ('case_id', 'patient_id', 'split', 'data_file', 'properties_file',
                          'data_sha256', 'properties_sha256', 'geometry', 'image', 'label',
                          'image_sha256', 'label_sha256'):
                require(row.get(field) == current.get(field), 'catalog/index mismatch: ' + case + '/' + field)
            for name, prefix, allowed in [('positives', 'G', allowed_gt), ('negatives', 'F', allowed_fp)]:
                for record in row[name]:
                    cid = record['component_id']
                    require(record['case_id'] == case and cid.startswith(case + ':' + prefix) and
                            cid.rsplit(':', 1)[1][1:].isdigit(), 'foreign component ID')
                    require(cid not in allowed, 'duplicate component ID')
                    allowed.add(cid)
        seen = set()
        for pair in self.catalog['pairs']:
            require(pair['case_id'] in expected and pair['gt_id'] in allowed_gt and pair['fp_id'] in allowed_fp,
                    'pair contains foreign/nontrain component')
            require(pair['gt_id'].rsplit(':', 1)[0] == pair['case_id'] == pair['fp_id'].rsplit(':', 1)[0], 'pair crosses patients')
            require(pair['gt_id'] not in seen, 'duplicate pair for GT component')
            seen.add(pair['gt_id'])
        self.index = index; self.max_points = int(max_points)
        require(self.max_points > 0, 'max_points must be positive')
        self.rng = np.random.RandomState(seed); self.counter = 0
        self.pairs = {p['gt_id']: p for p in self.catalog['pairs']}
        self.positives = sorted((case, record['component_id'])
            for case in self.catalog['train_cases'] for record in self.catalog['cases'][case]['positives'])
        require(self.positives, 'catalog has no GT components')
        self._cache = None
        # Validate hashes once on attach; data are immutable during a run.
        for case in self.catalog['train_cases']:
            row = self.catalog['cases'][case]
            require(digest(row['masks_file']) == row['masks_sha256'], 'component masks changed: ' + case)
            require(row['split'] == 'train' and index['cases'][case]['split'] == 'train', 'nontrain catalog entry')

    def state_dict(self):
        return {'rng_state': self.rng.get_state(), 'counter': self.counter,
                'catalog_sha256': self.catalog_sha256, 'max_points': self.max_points}

    def load_state_dict(self, state):
        require(state['catalog_sha256'] == self.catalog_sha256, 'resume catalog changed')
        require(state['max_points'] == self.max_points, 'resume point budget changed')
        self.rng.set_state(state['rng_state']); self.counter = int(state['counter'])

    def _case(self, case):
        # One-case cache bounds RAM for full CT datasets.
        if self._cache is None or self._cache[0] != case:
            row = self.index['cases'][case]
            require(row['split'] == 'train', 'auxiliary loader cannot access val/target')
            with np.load(row['data_file'], allow_pickle=False) as archive:
                data = archive['data'].copy()
            with np.load(self.catalog['cases'][case]['masks_file'], allow_pickle=False) as archive:
                masks = {k: archive[k].copy() for k in ('gt', 'fp')}
            self._cache = (case, data, masks, GeometryTrace.from_dict(row['geometry']))
        return self._cache[1:]

    def _cap(self, points):
        if len(points) <= self.max_points:
            return points.copy()
        return points[self.rng.choice(len(points), self.max_points, replace=False)]

    def prepare(self, trainer, step):
        import torch
        from .auxiliary import intensity_views
        case, gt_id = self.positives[int(self.rng.randint(len(self.positives)))]
        self.counter += 1
        data, labels, geometry = self._case(case)
        gt_mask = labels['gt'] == _number(gt_id); all_gt = labels['gt'] > 0
        gt = Component(case, gt_id, np.argwhere(gt_mask), geometry, 'gt')
        pair = self.pairs.get(gt_id); support = None; reason = 'no_pair'
        if pair:
            fp_id = pair['fp_id']; fp_mask = labels['fp'] == _number(fp_id)
            fp = Component(case, fp_id, np.argwhere(fp_mask), geometry, 'fp')
            support = pair_supports(gt, fp, all_gt, geometry, self.catalog['patch_shape'], self.catalog['c'])
            if support['valid']:
                # The serialized shared crop is immutable across variants and recovery.
                require(support['gt_crop'].to_dict() == pair['gt_crop'] and support['fp_crop'].to_dict() == pair['fp_crop'], 'catalog crop changed')
            else:
                reason = support['reason']
        paired = support is not None and support['valid']
        crop_gt = support['gt_crop'] if paired else make_crop_trace(gt.points_world.mean(axis=0), self.catalog['patch_shape'], geometry)
        if not (geometry.world_valid(gt.points_world) & crop_gt.world_valid(gt.points_world)).all():
            return None
        crops = [crop_gt] + ([support['fp_crop']] if paired else [])
        tensors, targets, affines, cores, rings2, rings3, keeps, valids = [], [], [], [], [], [], [], []
        for index, crop in enumerate(crops):
            ct, valid = extract_crop(data[0:1], crop, 0.)
            target, _ = extract_crop(data[-1:], crop, -1.)
            # -1 is a real ignore region, not background. The trainer's aux
            # loss adapter removes it from Dice/CE; keep/pooling never sample it.
            if paired:
                name = 'gt' if index == 0 else 'fp'
                core = self._cap(support['G3'][name]['core_world'])
                ring2 = self._cap(support['G2'][name]['ring_world'])
                ring3 = (ring2.copy() if np.array_equal(support['G2'][name]['ring_world'], support['G3'][name]['ring_world'])
                         else self._cap(support['G3'][name]['ring_world']))
            else:
                core = self._cap(gt.points_world); ring2 = ring3 = np.empty((0, 3))
            views = intensity_views(ct, self.rng, valid)
            for view in views:
                tensors.append(view); targets.append(target); affines.append(crop.affine)
                cores.append(core); rings2.append(ring2); rings3.append(ring3)
                keeps.append(gt.points_world if index == 0 else None); valids.append(valid)
        device = next(trainer.network.parameters()).device
        return {'data': torch.from_numpy(np.stack(tensors)).to(device),
                'target': torch.from_numpy(np.stack(targets)).to(device),
                'core_points': cores, 'ring_points_g2': rings2, 'ring_points_g3': rings3,
                'crop_affines': affines, 'keep_points': keeps, 'valid_masks': np.stack(valids),
                'has_pair': paired, 'pair_id': gt_id + '/' + (pair['fp_id'] if paired else 'GT-only'),
                'reason': 'paired' if paired else reason}
