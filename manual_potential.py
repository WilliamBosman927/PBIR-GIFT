"""Fixed momentum-to-risk score for the optional hand-designed control."""

import ast


MANUAL_POTENTIAL_ID = 'five_day_momentum_to_risk_v1'

# Use only raw observations retained in the first 120 fields of revise_state.
# Copy the function into each frozen artifact so it replays without this module.
_SCORING_FUNCTION = '''def intrinsic_reward(updated_s):
    import numpy as np
    adjusted_close = np.asarray(updated_s[5:120:6], dtype=float)
    if adjusted_close.size != 20 or not np.all(np.isfinite(adjusted_close)):
        return 0.0
    if np.any(adjusted_close <= 0):
        return 0.0
    daily_log_returns = np.diff(np.log(adjusted_close))
    five_day_momentum = np.sum(daily_log_returns[-5:])
    daily_volatility = max(float(np.std(daily_log_returns)), 0.001)
    return float(np.tanh(five_day_momentum / (np.sqrt(5.0) * daily_volatility)))
'''


def replace_score_with_manual_potential(source: str) -> str:
    """Keep the generated feature code and replace its standalone score."""
    tree = ast.parse(source)
    definitions = [node for node in tree.body
                   if isinstance(node, ast.FunctionDef) and node.name == 'intrinsic_reward']
    if len(definitions) != 1:
        raise ValueError("Manual score requires exactly one top-level intrinsic_reward")
    score = definitions[0]
    # A helper or revise_state that refers to the score could silently change
    # the generated features after substitution. Reject that dependency.
    if any(isinstance(node, ast.Name) and node.id == 'intrinsic_reward'
           for statement in tree.body if statement is not score
           for node in ast.walk(statement)):
        raise ValueError("The generated interface uses intrinsic_reward outside its definition")
    start_line = min([score.lineno] + [decorator.lineno for decorator in score.decorator_list])
    lines = source.splitlines(keepends=True)
    return ''.join(lines[:start_line - 1]) + _SCORING_FUNCTION + ''.join(lines[score.end_lineno:])
