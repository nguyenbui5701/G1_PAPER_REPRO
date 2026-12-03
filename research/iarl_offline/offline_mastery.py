"""R8E2 offline reference; never imported by simulator or PPO.

Episode-level evidence, not a runtime scheduler. Upstream must bind one
predeclared assigned episode to true committed events and R8E1 strict labels.
"""
from dataclasses import dataclass
from collections import Counter

MOTIONS = tuple(range(6))  # native h4_motion IDs; do not use DEV profiles
STATUSES = ('success', 'unsafe', 'incomplete', 'censored', 'not_reached')
SPLITS = ('train', 'validation', 'test')
ROLES = ('protected', 'learning')


@dataclass(frozen=True)
class EpisodeEvidence:
    episode: str
    block: int
    motion: int
    tier: int
    role: str
    split: str
    status: str


def census(rows):
    """Reject duplicate assignment IDs; count assigned, not only reached rows."""
    counts = {}
    seen = set()
    for row in rows:
        if (not isinstance(row, EpisodeEvidence) or not isinstance(row.episode, str)
                or not row.episode or type(row.block) is not int or row.block < 0
                or type(row.motion) is not int or row.motion not in MOTIONS or type(row.tier) is not int
                or not 1 <= row.tier <= 4 or row.role not in ROLES
                or row.split not in SPLITS or row.status not in STATUSES):
            raise ValueError('R8E2_ROW')
        if row.episode in seen:
            raise ValueError('R8E2_DUPLICATE_EPISODE')
        seen.add(row.episode)
        key = (row.block, row.motion, row.tier, row.role, row.split)
        counts.setdefault(key, Counter())[row.status] += 1
    return {key: {s: c[s] for s in STATUSES} for key, c in counts.items()}


def window_checks(counts):
    """Prospective descriptive design checks, not statistical inference.

    Unknown and unreached are included in assigned denominator. Unsafe includes
    physical termination; incomplete is observed horizon without completion.
    No claims about real data or frozen gate passage are made by this helper.
    """
    if (set(counts) != set(STATUSES) or any(type(n) is not int or n < 0
                                              for n in counts.values())):
        raise ValueError('R8E2_COUNTS')
    n = sum(counts.values())
    reached = n - counts['not_reached']
    unknown = counts['censored'] + counts['not_reached']
    return {'assigned': n >= 64,
            'reached': n > 0 and 10 * reached >= 9 * n,
            'strict_success': n > 0 and 5 * counts['success'] >= 3 * n,
            'unsafe': n > 0 and 10 * counts['unsafe'] <= n,
            'unknown': n > 0 and 10 * unknown <= n}


def advancement(rows, *, motion, tier, completed_block, protected_ok):
    """Suggest advance at most one tier after two consecutive closed blocks.

    Only learning-role train split may influence the decision. protected_ok
    must be externally verified (True), including applicable exposure budgets;
    None or False fail closed. No schedule, environment, or state is mutated.
    """
    if (type(motion) is not int or motion not in MOTIONS or type(tier) is not int or not 1 <= tier <= 4
            or type(completed_block) is not int or completed_block < 0
            or protected_ok is not None and type(protected_ok) is not bool):
        raise ValueError('R8E2_REQUEST')
    rows = tuple(rows)
    table = census(rows)
    if any(row.block > completed_block for row in rows):
        raise ValueError('R8E2_FUTURE_BLOCK')
    zero = {s: 0 for s in STATUSES}
    blocks = (completed_block - 1, completed_block)
    checks = {b: window_checks(table.get((b, motion, tier, 'learning', 'train'), zero))
              for b in blocks}
    eligible = (completed_block >= 1 and protected_ok is True
                and all(all(c.values()) for c in checks.values()))
    return {'decision': 'ADVANCE' if eligible and tier < 4 else 'HOLD',
            'next_tier': tier + int(eligible and tier < 4), 'checks': checks,
            'protected_ok': protected_ok}


def predictor_admission(rows):
    """Minimum class-support screen for a diagnostic head; not calibration PASS.

    One assigned episode per label, all three splits separate. These proposed
    minima do not certify statistical power. No fitting or selection here.
    """
    table = census(rows)
    out = {split: {'positive': 0, 'negative': 0} for split in SPLITS}
    for key, c in table.items():
        split = key[-1]
        out[split]['positive'] += c['success']
        out[split]['negative'] += c['unsafe'] + c['incomplete']
    return {'counts': out, 'admitted': all(min(c.values()) >= 32 for c in out.values())}
