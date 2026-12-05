"""Read-only event/LC association audit. Not a recovery label or runtime gate."""
import numpy as np

UNSAFE = ('joint', 'ctrl', 'force', 'foot', 'terminal')
BREAK = ('boundary', 'changed', 'timeout', 'truncation', 'event')


def inspect(trace, rows):
    """Keep original outcomes; never select a replacement chain after closure.

    Diagnostic-only chronology, not evidence that the push caused a chain.
    First eligible post-action row determines the prospective anchor; its
    successor validity is checked separately, never used to choose another.
    """
    shape = trace['episode'].shape
    if shape != (608, 128) or len({r['lane'] for r in rows}) != len(rows):
        raise ValueError('R6B12_SHAPE_OR_DUPLICATE')
    out = []
    for r in rows:
        l, t = r['lane'], r['event']
        if not 0 <= l < 128 or not -1 <= t < 608:
            raise ValueError('R6B12_INDEX')
        if t < 0:
            continue
        if not trace['event'][t, l] or trace['episode'][t, l] != r['episode']:
            raise ValueError('R6B12_EVENT_ID')
        first = close = -1
        completion = False
        end = min(t + 101, shape[0])
        window = 'CENSORED'
        for u in range(t, end):
            if trace['episode'][u, l] != r['episode'] or (u > t and trace['boundary'][u, l]):
                break
            if any(trace[k][u, l] for k in UNSAFE):
                window = 'UNSAFE'
                break
            if (any(trace[k][u, l] for k in ('changed', 'timeout', 'truncation'))
                or trace['motion'][u, l] != r['motion']
                or trace['actor_motion'][u, l] != r['motion']
                or (u > t and trace['event'][u, l])):
                break
            if u > t and close < 0:
                if first < 0 and trace['eligible'][u, l]:
                    first = u
                if trace['close_reason'][u, l]:
                    close = u
                    completion = bool(first >= 0 and trace['eligible'][u, l]
                                      and trace['attain'][u, l] & 4
                                      and trace['close_reason'][u, l] == 7)
            if u == t + 100:
                window = 'SAFE_WINDOW'
        if window != r['window']:
            raise ValueError('R6B12_WINDOW_MISMATCH')
        anchor = first + 1 if 1 <= first - t <= 60 and first != close else -1
        valid = bool(anchor >= 0 and anchor < end
            and trace['episode'][anchor, l] == r['episode']
            and trace['motion'][anchor, l] == r['motion']
            and trace['actor_motion'][anchor, l] == r['motion']
            and not any(trace[k][anchor, l] for k in UNSAFE + BREAK)
            and np.array_equal(trace['pre'][anchor, l, 9:12], trace['post'][anchor, l, 9:12]))
        out.append(dict(lane=l, tier=r['tier'], group=r['group'], motion=r['motion'],
            original_label=r['label'], original_anchor=r['anchor'], window=window,
            first_eligible_age=first-t if first >= 0 else None,
            diagnostic_anchor=anchor, diagnostic_endpoint_valid=valid,
            first_close_age=close-t if close >= 0 else None,
            completion_in_first_chain=completion,
            event_attribution_verified=False, learning_credit_authorized=False))
    return out
