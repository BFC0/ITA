"""One supervised hidden layer followed by a LightGBM regressor."""
from pathlib import Path
import sys

import lightgbm as lgb
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'lgbm'))
from train import transform


def fit_hidden(x, y, width, config):
    torch.set_num_threads(4)
    torch.manual_seed(config['seed'])
    inputs = torch.as_tensor(np.ascontiguousarray(x), dtype=torch.float32)
    y = np.asarray(y)
    target = torch.as_tensor((y - y.mean()) / y.std(), dtype=torch.float32)
    network = torch.nn.Sequential(torch.nn.Linear(x.shape[1], width), torch.nn.Tanh(),
                                  torch.nn.Linear(width, 1))
    optimizer = torch.optim.AdamW(network.parameters(), lr=config['learning_rate'],
                                 weight_decay=config['weight_decay'])
    for _ in range(config['epochs']):
        batches = torch.randperm(len(inputs)).split(config['batch_size'])
        for batch in batches:
            optimizer.zero_grad(set_to_none=True)
            loss = torch.nn.functional.mse_loss(network(inputs[batch]).squeeze(1), target[batch])
            loss.backward()
            optimizer.step()
    layer = network[0]
    return layer.weight.detach().numpy().copy(), layer.bias.detach().numpy().copy()


def design(x, weight, bias):
    hidden = np.tanh(x @ weight.T + bias)
    return np.column_stack((x, hidden))


def feature_names(state, width):
    return state['features'] + [f'nn_hidden_{i + 1:02d}' for i in range(width)]


def predict(frame, path, state):
    with np.load(path.with_suffix('.npz'), allow_pickle=False) as weights:
        matrix = design(transform(frame, state), weights['weight'], weights['bias'])
    booster = lgb.Booster(model_file=str(path.with_suffix('.txt')))
    if booster.feature_name() != feature_names(state, matrix.shape[1] - len(state['features'])):
        raise ValueError('Frozen preprocessing and LightGBM features differ')
    return booster.predict(matrix, num_threads=4)
