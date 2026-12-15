import ast

import numpy as np
import pytest

from code_sandbox import validate
from manual_potential import replace_score_with_manual_potential


GENERATED = '''
import numpy as np

def revise_state(s):
    return np.concatenate([s, [s[0] + 7]])

def intrinsic_reward(s):
    return 0.5

def helper(s):
    return s[0]
'''


def test_manual_score_preserves_features_and_uses_only_past_adjusted_closes():
    source = replace_score_with_manual_potential(GENERATED)
    assert source.startswith(GENERATED.split('def intrinsic_reward')[0])
    assert source.endswith('def helper(s):\n    return s[0]\n')
    old = validate(GENERATED)
    new = validate(source)
    assert old['ok'] and new['ok']
    r = np.array([0.01, -0.02, 0.015, -0.01, 0.012] * 3 + [0.02, 0.03, -0.01, 0.01])
    state = np.linspace(10, 30, 120)
    state[5:120:6] = 100 * np.exp(np.cumsum(np.r_[0, r]))
    updated = new['revise_state'](state)
    assert np.array_equal(old['revise_state'](state), updated)
    expected = np.tanh(sum(r[-5:]) / (np.sqrt(5) * np.std(r)))
    assert new['intrinsic_reward'](updated) == pytest.approx(expected)
    updated[120:] = -99999
    assert new['intrinsic_reward'](updated) == pytest.approx(expected)
    updated[5] = 0
    assert new['intrinsic_reward'](updated) == 0.0


def test_rejects_references_that_might_change_generated_features():
    source = GENERATED.replace('s[0] + 7', 'intrinsic_reward(s)')
    with pytest.raises(ValueError, match='outside its definition'):
        replace_score_with_manual_potential(source)


def test_flat_history_is_neutral_and_score_is_standalone():
    # Standard stand-alone code artifacts can be read by the existing replay path.
    manual = replace_score_with_manual_potential(GENERATED)
    assert sum(n.name == 'intrinsic_reward' for n in ast.parse(manual).body
               if isinstance(n, ast.FunctionDef)) == 1
    assert validate(manual)['intrinsic_reward'](np.ones(121)) == 0.0
