# Multi-robot task allocation under robot failures and message loss

**Question:** how do task allocation methods degrade when robots break down or messages get lost?

## Main findings (10 robots, 40 tasks, mean of 30 seeds)

Ticks needed to finish all tasks (lower is better):

| Method | Ideal | 50% loss | 90% loss | 25% robots fail |
|---|---|---|---|---|
| Greedy | 103.9 | 104.1 | 104.7 | 119.4 |
| Auction (1 task) | 73.7 | 78.2 | 89.2 | 85.3 |
| Bundle auction (3 tasks) | 65.8 | 68.6 | 79.3 | 78.9 |
| Hungarian (centralized reference) | 63.2 | n/a | n/a | 74.2 |

- The bundle auction was the best decentralized method, about 4% slower than the centralized reference in ideal conditions.
- Both auctions tolerated moderate loss well: 50% loss added about 4-6% to finish time. At 90% loss it added about 21%.
- Greedy barely changed with message loss because it hardly relies on messages, but it was the slowest.
- Robot failures hurt more than 50% message loss.
- All tasks were completed in every one of the 5,400 runs.

![Message loss](results/message_loss.png)
![Robot failures](results/robot_failure.png)

## Methods
| Name | How a robot picks tasks |
|---|---|
| `greedy` | Nearest task it does not know to be finished |
| `auction` | Claims one task; the lowest travel distance wins |
| `bundle` | Claims up to 3 tasks in sequence; a simplified method inspired by CBBA, **not** full CBBA |
| `hungarian` | Central planner with perfect information, re-solved every tick |

`hungarian` is a reference, not a proven optimum: it plans one task per robot at a time.

## Simulation
- 50x50 grid, one cell per tick, 3 ticks to complete a task
- Each message delivery is lost independently with the given probability
- Failed robots stop permanently between ticks 5 and 60; their claims expire after 10 ticks of silence
- A robot with every open task already claimed by others heads to the nearest one
- The same seed gives every method the same map and failures

## Reproduce
```bash
pip install -r requirements.txt
python -m pytest -q
python experiments.py   # about a minute; writes results/
```

## Limitations
- No collisions, obstacles or sensing noise
- All tasks are known from the start
- Message loss is random, not range-based or bursty
- Timeout (10) and bundle size (3) were not tuned or varied

## Next steps
Implement full CBBA, add range-limited communication, and study the effect of timeout and bundle size.
