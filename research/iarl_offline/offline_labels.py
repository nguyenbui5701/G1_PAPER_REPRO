"""R8E offline reference only: no simulator, optimizer, or runtime entrypoint.

A row describes an observed post-action outcome for a physical episode.
The upstream adapter must independently establish provenance, clock, safety,
command continuity and completion semantics. This module does not certify them.
"""
from dataclasses import dataclass
from hashlib import sha256


@dataclass(frozen=True)
class Outcome:
    episode: str
    tick: int
    unsafe: bool = False
    terminal: bool = False
    timeout: bool = False
    boundary: bool = False
    command_change: bool = False
    complete: bool = False
    push: bool = False


def lane_split(namespace: str, lane: int) -> str:
    """Keep every episode of a lane in one predictor split across epochs."""
    if not namespace or type(lane) is not int or lane < 0:
        raise ValueError('R8E_SPLIT_ID')
    n = int.from_bytes(sha256(f'{namespace}:{lane}'.encode()).digest()[:8], 'big') % 8
    return 'train' if n < 6 else 'validation' if n == 6 else 'test'


def dynamics_valid(row: Outcome) -> bool:
    """Ordinary one-step label only; no unobserved push or reset target."""
    return not (row.push or row.boundary or row.terminal or row.timeout or row.command_change)


def recovery_label(rows, horizon: int):
    """Strict-safe observed completion from first row, under recorded policy.

    Return (label, observed_ticks, reason), label None means censored.
    Unsafe or physical termination wins over simultaneous completion; timeout,
    reset, command change, gaps and insufficient follow-up censor. Repeat push
    is retained (not a censor), so this is not a no-future-disturbance estimate.
    The first row is an eligible anchor validated by the caller.
    """
    if type(horizon) is not int or horizon <= 0 or not rows:
        raise ValueError('R8E_WINDOW')
    episode, start = rows[0].episode, rows[0].tick
    if not episode or type(start) is not int or start < 0:
        raise ValueError('R8E_ANCHOR')
    for i, row in enumerate(rows[:horizon]):
        if row.episode != episode or row.tick != start + i or row.boundary:
            return None, i, 'boundary_or_gap'
        if row.unsafe or row.terminal:
            return 0, i + 1, 'unsafe_or_terminal'
        if row.timeout or row.command_change:
            return None, i, 'timeout_or_command'
        if row.complete:
            return 1, i + 1, 'strict_complete'
    if len(rows) < horizon:
        return None, len(rows), 'insufficient_followup'
    return 0, horizon, 'horizon_without_completion'
