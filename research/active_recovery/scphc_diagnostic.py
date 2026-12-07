"""Held SCPHC R1/R2 diagnostic contract. Pure host functions; no dispatch."""
from dataclasses import dataclass
import math

ID = 'H4-IARL-V1-SCPHC-R1R2-DIAG'
OUT = 'm463_runs/m470_h4_iarl_v1_scphc_r1r2_diag'
MARKER = 'H4IARL_V1_SCPHC_R1R2_DIAG_GO'  # reserved name, not issued
SEEDS = (18421001, 18421003, 18421007, 18421009)
MOTIONS = ('stand', 'turn_left')
DIRECTIONS = ('left', 'right')
# Deterministic strata within old training ranges, not samples from its RNG.
# (due age, repeat gap, baseline contact target, alternate contact target)
STRATA = ((240, 15, 0, 1), (260, 20, 1, 2),
          (280, 25, 2, 1), (300, 30, 0, 2))
LEVELS = ((.10, .07), (.20, .14), (.30, .21), (.40, .28), (.50, .35))
HORIZON = 600
DT = .02
FALLBACK = 8
GROUPS = 112
LOGICAL = 336
RESETS = 112
PHYSICAL_CAP = 138600
REPORT_CAP = 256 * 1024**2


def require(ok, label):
    if not ok:
        raise ValueError('SCPHC_DIAG_' + label)


@dataclass(frozen=True)
class Scenario:
    seed: int
    motion: str
    direction: str
    level: int
    arm: str
    due_age: int
    gap: int
    target: int

    @property
    def magnitudes(self):
        return LEVELS[self.level - 1]

    @property
    def key(self):
        return (self.seed, self.motion, self.direction, self.level, self.arm)

    @property
    def cap(self):
        # OFF 600; first/second suffixes start at age+1, no prefix reexecution.
        return HORIZON + (HORIZON - self.due_age) + (HORIZON - self.due_age - self.gap)


def scenarios():
    out = []
    for seed, (due, gap, baseline, alternate) in zip(SEEDS, STRATA):
        for motion in MOTIONS:
            for direction in DIRECTIONS:
                for level in range(1, 6):
                    out.append(Scenario(seed, motion, direction, level, 'R1', due, gap, baseline))
                    if level in (3, 5):
                        out.append(Scenario(seed, motion, direction, level, 'R2', due, gap, alternate))
    require(len(out) == GROUPS and len({s.key for s in out}) == GROUPS, 'PLAN_KEYS')
    require(sum(s.arm == 'R1' for s in out) == 80 and sum(s.arm == 'R2' for s in out) == 32, 'PLAN_ARMS')
    require(sum(s.cap for s in out) == PHYSICAL_CAP, 'PLAN_CAP')
    require(all(s.due_age + FALLBACK + s.gap + FALLBACK + 1 + 250 <= HORIZON for s in out), 'PLAN_TAIL')
    return tuple(out)


def tick(age):
    require(type(age) is int and age >= 0, 'AGE')
    return age + 1


def ready(s, age, contact_side, live, first_age=None):
    """Causal rule from legacy phase/side matching; age is pre-step zero-based."""
    require(type(age) is int and age >= 0 and type(contact_side) is int and contact_side in range(4)
            and type(live) is bool, 'PRESTATE')
    require(first_age is None or (type(first_age) is int and s.due_age <= first_age <= s.due_age + FALLBACK), 'FIRST_AGE')
    due = s.due_age if first_age is None else first_age + s.gap
    phase = 2 if contact_side == 3 else (1 if contact_side in (1, 2) else 0)
    matched = (s.target == 0 or s.target == phase) if first_age is None else contact_side == (1 if s.direction == 'left' else 2)
    if not live or not due <= age <= due + FALLBACK:
        return 'NONE'
    if matched:
        return 'MATCH'
    return 'DEADLINE' if age == due + FALLBACK else 'NONE'


def actual_delta_ok(s, ordinal, heading, dx, dy):
    require(type(ordinal) is int and ordinal in (1, 2), 'ORDINAL')
    if not all(type(v) in (int, float) and math.isfinite(v) for v in (heading, dx, dy)):
        return False
    mag = s.magnitudes[ordinal - 1] * (1 if s.direction == 'left' else -1)
    return abs(dx + math.sin(heading) * mag) <= 2e-6 and abs(dy - math.cos(heading) * mag) <= 2e-6


def physical_rows(s, off_n, single_suffix_n, double_suffix_n, first_age=None, second_age=None):
    """Shared-prefix row accounting; terminal and event witnesses checked by reader."""
    require(all(type(n) is int and n >= 0 for n in (off_n, single_suffix_n, double_suffix_n)) and 0 < off_n <= HORIZON, 'ROW_COUNTS')
    require(first_age is None or (type(first_age) is int and s.due_age <= first_age <= s.due_age + FALLBACK), 'FIRST_AGE')
    require((first_age is None) == (single_suffix_n == 0), 'FIRST_SUFFIX')
    if first_age is not None:
        require(off_n >= first_age and first_age + single_suffix_n <= HORIZON, 'FIRST_ROWS')
    require(second_age is None or (first_age is not None and type(second_age) is int and first_age + s.gap <= second_age <= first_age + s.gap + FALLBACK), 'SECOND_AGE')
    require((second_age is None) == (double_suffix_n == 0), 'SECOND_SUFFIX')
    if second_age is not None:
        require(first_age + single_suffix_n >= second_age and second_age + double_suffix_n <= HORIZON, 'SECOND_ROWS')
    n = off_n + single_suffix_n + double_suffix_n
    require(n <= s.cap, 'GROUP_CAP')
    return n


def selftest():
    ss = scenarios()
    require(sum(s.cap for s in ss) == 138600, 'TEST_CAP')
    s = next(s for s in ss if s.arm == 'R2' and s.seed == SEEDS[0] and s.direction == 'left')
    require(tick(s.due_age) == 241, 'TEST_CLOCK')
    require(ready(s, 240, 3, True) == 'NONE' and ready(s, 240, 1, True) == 'MATCH', 'TEST_PHASE')
    require(ready(s, 248, 3, True) == 'DEADLINE' and ready(s, 249, 3, True) == 'NONE', 'TEST_DEADLINE')
    require(ready(s, 255, 2, True, 240) == 'NONE' and ready(s, 255, 1, True, 240) == 'MATCH', 'TEST_REPEAT')
    require(ready(s, 263, 2, True, 240) == 'DEADLINE' and ready(s, 255, 1, False, 240) == 'NONE', 'TEST_LIVE')
    require(actual_delta_ok(s, 1, 0., 0., .30) and not actual_delta_ok(s, 1, 0., 0., .50), 'TEST_DELTA')
    r = next(s for s in ss if s.direction == 'right' and s.level == 5)
    require(actual_delta_ok(r, 2, math.pi / 2, .35, 0.) and not actual_delta_ok(r, 2, 0., 0., .35), 'TEST_DIRECTION')
    require(physical_rows(s, 600, 360, 345, 240, 255) == s.cap, 'TEST_PREFIX')
    require(physical_rows(s, 200, 0, 0) == 200, 'TEST_NONEXPOSURE')
    for args in ((600, 360, 345, 239, 255), (600, 360, 345, 240, 254), (600, 361, 345, 240, 255)):
        try:
            physical_rows(s, *args)
        except ValueError:
            continue
        raise ValueError('SCPHC_DIAG_TEST_REJECT')
    return 'SCPHC_DIAG_PURE_CONTRACT_PASS'
