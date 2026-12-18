## Task
{TASK_CARD}

## Shared helpers (skills/_common.py)
```python
{COMMON}
```

## Current skill
```python
{SOURCE}
```

## Earlier turns
{HISTORY}

## Runs of the last turn (check = ground truth after the run, returned = what the skill reported)
```json
{LAST_RUNS}
```

## Your turn
1. For each failed seed, say from `returned` which measurement went wrong. If `returned` does not tell, first add the
   diagnostic and stop there.
2. Make one change to `skills/<task>.py` (or `_common.py`) that removes the cause, not the symptom.
3. Answer with one line: `NOTE: <what failed> -> <what changed>`. The factory runs the next turn.
