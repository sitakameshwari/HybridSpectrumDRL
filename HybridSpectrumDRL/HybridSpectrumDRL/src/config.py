from pathlib import Path
import yaml
import numpy as np
import random
import torch

ROOT = Path(__file__).resolve().parents[1]
PROFILES = {'quick':'quick_test.yaml','development':'development.yaml','full':'full_experiment.yaml'}
SCENARIOS = {'low': (4,.06,.14), 'medium': (6,.10,.10), 'high': (8,.15,.10)}

def config(mode='quick', override=None):
    with open(ROOT/'configs/default.yaml') as f: c=yaml.safe_load(f)
    with open(ROOT/'configs'/PROFILES[mode]) as f: c.update(yaml.safe_load(f) or {})
    if override:
        if isinstance(override,(str,Path)):
            with open(override) as f: override=yaml.safe_load(f) or {}
        unknown=set(override)-set(c)
        if unknown: raise ValueError(f'Unknown config keys: {unknown}')
        c.update(override)
    validate(c)
    return c

def validate(c):
    if c['scenario'] not in SCENARIOS: raise ValueError('Unknown congestion scenario')
    if c['channels']<1 or c['history']<1 or c['horizon']<1 or not c['powers_w']: raise ValueError('Invalid dimensions')
    if min(c['powers_w'])<=0 or c['slot_seconds']<=0 or c['rate_ref_mbps']<=0: raise ValueError('Positive powers, slot and rate required')
    if not 0<=c['lambda_min']<=c['lambda_max']<=1: raise ValueError('Invalid fusion bounds')
    if c['pretrain_slots']<=c['history'] or c['replay_size']<c['batch_size'] or c['online_buffer']<c['batch_size']: raise ValueError('Insufficient trace or replay capacity')
    if c['train_episodes']<1 or c['slots']<1 or c['test_episodes']<1: raise ValueError('Invalid experiment budget')
    if c['warmstart_episodes']<0 or c['warmstart_episodes']>c['train_episodes']: raise ValueError('Warm-start must be within training budget')
    if c['replay_warmup']>c['replay_size']: raise ValueError('Replay warmup exceeds capacity')
    if any(not 0<=c[k]<=1 for k in ('miss_detection','false_alarm','error_smoothing','gamma')): raise ValueError('Invalid probability')
    if c['observation_delay']<0 or c['csi_delay']<0: raise ValueError('Invalid delay')

def seed_everything(seed, threads=1):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    if torch.cuda.is_available(): torch.cuda.manual_seed_all(seed)
    torch.set_num_threads(threads)
    torch.backends.cudnn.deterministic=True; torch.backends.cudnn.benchmark=False

def scenario_values(c):
    users,p01,p10=SCENARIOS[c['scenario']]
    return (c['users'] if c['scenario']=='medium' else users),p01,p10
