"""Independent validation checkpoints for the fixed-function PPO experiment."""

from contextlib import contextmanager
from datetime import date
import math
import random

import numpy as np
import torch


def _period(value, name):
    if not isinstance(value, (list, tuple)) or len(value) != 2:
        raise ValueError(f"{name} must contain two ISO dates")
    start, end = (date.fromisoformat(str(day)) for day in value)
    if end < start:
        raise ValueError(f"{name} ends before it starts")
    return start.isoformat(), end.isoformat()


@contextmanager
def _validation_mode(agent):
    """Isolate checkpoint evaluation from the training random streams."""
    python_state = random.getstate()
    numpy_state = np.random.get_state()
    actor_was_training = agent.actor.training
    cuda_devices = [agent.device] if agent.device.type == 'cuda' else []
    try:
        with torch.random.fork_rng(devices=cuda_devices), torch.no_grad():
            agent.actor.eval()
            yield
    finally:
        agent.actor.train(actor_was_training)
        random.setstate(python_state)
        np.random.set_state(numpy_state)


class LearningCurve:
    """Measure validation Sharpe against training steps without model selection."""

    def __init__(self, settings, train_period, test_period, total_episodes):
        self.train_period = _period(train_period, 'training period')
        self.validation_period = _period(settings.get('validation_period'),
                                         'learning_curve.validation_period')
        self.test_period = _period(test_period, 'final test period')
        if 'test_period' in settings and _period(
                settings['test_period'], 'learning_curve.test_period') != self.test_period:
            raise ValueError("learning_curve.test_period must equal experiment.test_period")
        if not (self.train_period[1] < self.validation_period[0]
                and self.validation_period[1] < self.test_period[0]):
            raise ValueError("Learning curves require chronological, disjoint training, "
                             "validation and final test periods")
        self.every_episodes = settings.get('every_episodes', 5)
        if type(self.every_episodes) is not int or self.every_episodes < 1:
            raise ValueError("every_episodes must be a positive integer")
        if type(total_episodes) is not int or total_episodes < 1:
            raise ValueError("The learning curve needs at least one training episode")
        self.total_episodes = total_episodes
        self.total_steps = 0
        self.updates = []
        self.points = []

    def record_update(self, episode, steps, update):
        self.total_steps += steps
        self.updates.append({
            'episode': episode, 'training_steps': self.total_steps,
            'rollout_steps': steps, **update,
        })

    def checkpoint(self, episode, agent, evaluate):
        if episode % self.every_episodes and episode != self.total_episodes:
            return
        with _validation_mode(agent):
            result = evaluate(self.validation_period)
        sharpe = float(result['validation_sharpe'])
        scored_days = len(result['validation_returns'])
        if scored_days < 2 or not math.isfinite(sharpe):
            raise ValueError("Learning-curve validation requires at least two scored "
                             "returns and a finite Sharpe ratio")
        self.points.append({
            'episode': episode, 'training_steps': self.total_steps,
            'validation_sharpe': sharpe, 'validation_scored_steps': scored_days,
        })

    def result(self):
        if not self.updates or self.points[-1]['episode'] != self.total_episodes:
            raise ValueError("The learning curve is incomplete")
        area = sum(
            (b['training_steps'] - a['training_steps'])
            * (a['validation_sharpe'] + b['validation_sharpe']) / 2
            for a, b in zip(self.points, self.points[1:])
        )
        return {
            'training_period': list(self.train_period),
            'validation_period': list(self.validation_period),
            'test_period': list(self.test_period),
            'every_episodes': self.every_episodes,
            'total_training_steps': self.total_steps,
            'normalized_validation_sharpe_auc': area / self.total_steps,
            'points': self.points, 'training_updates': self.updates,
        }
