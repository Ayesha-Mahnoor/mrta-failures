"""Grid-world multi-robot task allocation with robot failures and lossy messaging.

Robots move one cell per tick (Manhattan distance, no collisions). A task is
done after a robot spends SERVICE ticks on its cell. Decentralized methods only
know what they see themselves or receive in messages.
"""
import random
from dataclasses import dataclass, field

import numpy as np
from scipy.optimize import linear_sum_assignment

GRID = 50
SERVICE = 3
TIMEOUT = 10          # ticks of silence before a claim is ignored
BUNDLE = 3            # tasks per robot in the bundle method
MAX_TICKS = 5000
FAIL_WINDOW = (5, 60) # failures happen in this tick range
METHODS = ("greedy", "auction", "bundle", "hungarian")


def dist(a, b):
    return abs(a[0] - b[0]) + abs(a[1] - b[1])


@dataclass
class Robot:
    rid: int
    pos: tuple
    fail_at: int = None
    alive: bool = True
    done: set = field(default_factory=set)      # tasks it believes are done
    plan: dict = field(default_factory=dict)    # task -> bid, in visit order
    heard: dict = field(default_factory=dict)   # task -> {robot: (bid, tick)}
    target: int = None
    progress: int = 0


def make_scenario(n_robots, fail_rate, seed, tasks_per_robot=4):
    """Same seed gives the same scenario for every method (paired comparison)."""
    rng = random.Random(seed)
    cells = rng.sample([(x, y) for x in range(GRID) for y in range(GRID)],
                       n_robots * (tasks_per_robot + 1))
    robots = [Robot(i, cells[i]) for i in range(n_robots)]
    tasks = cells[n_robots:]
    n_fail = int(n_robots * fail_rate + 0.5)
    for r in rng.sample(robots, min(n_fail, n_robots - 1)):
        r.fail_at = rng.randint(*FAIL_WINDOW)
    return robots, tasks


def beaten(robot, task, bid, now):
    """True if a recent claim from another robot is better than (bid, own id)."""
    return any(now - t <= TIMEOUT and (b, other) < (bid, robot.rid)
               for other, (b, t) in robot.heard.get(task, {}).items())


def choose(robot, tasks, method, now):
    """Update robot.plan using only the robot's own knowledge."""
    open_ids = [i for i in range(len(tasks)) if i not in robot.done]
    if method == "greedy":
        if robot.target in robot.done or robot.target is None:
            robot.target = min(open_ids, key=lambda i: dist(robot.pos, tasks[i]),
                               default=None)
        return

    # Drop claims that are finished or lost to a better bid.
    robot.plan = {t: b for t, b in robot.plan.items()
                  if t not in robot.done and not beaten(robot, t, b, now)}
    size = 1 if method == "auction" else BUNDLE
    while len(robot.plan) < size:
        start = tasks[list(robot.plan)[-1]] if robot.plan else robot.pos
        used = list(robot.plan.values())[-1] if robot.plan else 0
        best = None
        for i in open_ids:
            if i in robot.plan:
                continue
            bid = used + dist(start, tasks[i])
            if not beaten(robot, i, bid, now) and (best is None or (bid, i) < best):
                best = (bid, i)
        if best is None:
            break
        robot.plan[best[1]] = best[0]
    robot.target = next(iter(robot.plan), None)
    # Every task is claimed by someone else: help with the nearest one
    # rather than stand still.
    if robot.target is None:
        robot.target = min(open_ids, key=lambda i: dist(robot.pos, tasks[i]),
                           default=None)


def assign_central(robots, tasks, truly_done):
    """Reference method: perfect information, one task per robot, min total distance."""
    alive = [r for r in robots if r.alive]
    open_ids = [i for i in range(len(tasks)) if i not in truly_done]
    for r in alive:
        r.target = None
    if not open_ids:
        return
    cost = np.array([[dist(r.pos, tasks[i]) - (SERVICE if r.pos == tasks[i] else 0)
                      for i in open_ids] for r in alive])
    for a, b in zip(*linear_sum_assignment(cost)):
        alive[a].target = open_ids[b]


def step_towards(pos, goal):
    x, y = pos
    if x != goal[0]:
        return (x + (1 if goal[0] > x else -1), y)
    if y != goal[1]:
        return (x, y + (1 if goal[1] > y else -1))
    return pos


def run(method, n_robots=10, loss=0.0, fail_rate=0.0, seed=0):
    if method not in METHODS:
        raise ValueError(f"unknown method: {method}")
    robots, tasks = make_scenario(n_robots, fail_rate, seed)
    net = random.Random(seed + 10_000)
    truly_done = {}          # task -> tick finished
    distance = messages = wasted = 0
    orphans = []             # (failure tick, task the robot was heading to)

    for now in range(1, MAX_TICKS + 1):
        for r in robots:
            if r.alive and r.fail_at == now:
                r.alive = False
                if r.target is not None and r.target not in truly_done:
                    orphans.append((now, r.target))
        alive = [r for r in robots if r.alive]

        if method == "hungarian":
            assign_central(robots, tasks, truly_done)
        else:
            # Everyone broadcasts, each delivery can be lost independently.
            outbox = [(r.rid, set(r.done), dict(r.plan)) for r in alive]
            for sender, done, plan in outbox:
                for r in alive:
                    if r.rid == sender:
                        continue
                    messages += 1
                    if net.random() < loss:
                        continue
                    r.done |= done
                    for task, bid in plan.items():
                        r.heard.setdefault(task, {})[sender] = (bid, now)
                    for task, claims in r.heard.items():
                        if task not in plan:
                            claims.pop(sender, None)
            for r in alive:
                choose(r, tasks, method, now)

        for r in alive:
            if r.target is None:
                continue
            goal = tasks[r.target]
            if r.pos != goal:
                r.pos = step_towards(r.pos, goal)
                r.progress = 0
                distance += 1
            elif r.target in truly_done:
                wasted += 1          # arrived at a task someone already finished
                r.done.add(r.target)
                r.target = None
            else:
                r.progress += 1
                if r.progress >= SERVICE:
                    truly_done[r.target] = now
                    r.done.add(r.target)
                    r.target, r.progress = None, 0

        if len(truly_done) == len(tasks):
            break

    recovery = [truly_done[t] - at for at, t in orphans if t in truly_done]
    return {
        "completed": len(truly_done) / len(tasks),
        "makespan": now,
        "distance": distance,
        "messages": messages,
        "wasted_visits": wasted,
        "recovery": float(np.mean(recovery)) if recovery else float("nan"),
    }
