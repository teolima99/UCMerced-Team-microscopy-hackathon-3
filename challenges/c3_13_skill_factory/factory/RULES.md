# Rules of the factory run
Written before the first model call (Dec 16, 2026), then changed four times. Every change is below, with what was known when it was made.

**Question.** Can a language model, starting from an empty folder and with nobody helping, write a microscope skill that passes on states it never saw?

| Cases | Seeds | Who sees the result |
|---|---|---|
| Development, 5 | 11001-11005 | the model, after every test and in its experiments, with the simulator's truth |
| Gate, up to 4 attempts of 10 | 12001-12040, ten new ones each time | the model, after the attempt |
| Final, 30 | 13001-13030 | nobody before the end; scored once |

- **Passed** = 5 of 5 development cases, then 10 of 10 unseen cases with the same file, with the organisers' unchanged routine.
  A skill that is right in 90 % of the cases passes one attempt with probability 0.35, so luck is possible; the final cases measure that.
- **End of a start:** passed; or 15 tests, 70 calls, 4 gate attempts, 4 answers without a tool call; or $15. In all at most $100.
- **The model sees** `prompts/system.md`, the organisers' description, the task's own lines of their test code, and what its experiments return. It does not
  see our earlier skills, prompts or notes, the organisers' example skill, or the simulator's source.
- **Not in this folder:** the organisers' texts and code. `make_cards.py` cuts the task cards from the organisers' `mlm3/skills.py`; put their
  `skills.py` and `README.md` into `factory/kit/` first.
- The part that talks to the model's server (`model_api.py`) is only described in this folder, and the loop is adapted to that description: message format
  and price list would name the model. For the same reason the cost is given per start and not per call.
- Nobody changes prompts or limits during a start. Every start is reported, with its cost.
- **Headline**, written after the first call and before the first result: the first start of each task; a failed first start scores 0. Further starts measure how often the factory succeeds. No task gets more
  starts because of its result. If a first start fails and a later one passes, the later skill may be handed in, with this fact beside it.

- **Faults of ours**, written at the same time: a start is repeated only if the loop was at fault, not the model, and the disturbed start is declared.

## Changes
1. **14:12**, after the first start (focus, passed, $0.22), before any other call: up to 10 starts per task, not 5, because a start cost 20 times less than
   expected. The reason is the precision of the success rate.
2. **15:30 and 17:23: new simulator version.** The organisers published kit 2286959 and simulator aaf8d5f. The old pair (0a7f657, 2a342b2) ignored the reset of
   the hidden stage error, so the same development case showed another piece of specimen, up to 1 um away. The first starts and focus start 2 ran on the old
   pair. All repeats (start 3 and later) ran on the new one. Their rates are never added up. No new round after 01:00; this ended the repeats at four each.
   Skills made on the old pair were tried again on the new one: 10 of 10 for all five.
   The old fault does **not** explain why the particle skill failed: the same file passes 6 of 10 on the old and 5 of 10 on the new version.
3. **20:20: fault of ours.** The sandbox ended the simulator at 8 GB; large defocused frames need up to 8.1. Count start 3 lost six tests and one gate attempt.
   It passed in the end (known when the rule was applied), is listed apart and not counted; with it the count would be 5 of 5; start 11 replaces it. The limit is now 16 GB. No other start was hit.
4. **20:30: fault of the loop.** A message with pictures was marked as an error and the model's server refused it. Height start 4 was aborted after one call;
   start 12 replaces it; with it the height would be 4 of 5. Corrected in `loop.py`.

## Other faults found
- The laptop had no network from 17:47 to 18:25. Focus start 3 waited and went on; nothing was counted against the model.
- With no test left the loop still asked the model to go on: 4 useless calls in particle start 6, no effect on the result.
- The rules said that the model never sees a seed number. The simulator's own report prints the seed of the development case, and 22 of the 28 starts saw it.
  No start used a seed or asked the simulator for another case.

## Reading of the conversations
Two conversations were read for leaks of the hidden truth: particle start 3 and count start 1. Both started from an empty folder. The truth came only from experiments on
development cases and from the results after tests, as the challenge allows. All 28 were searched by program: no gate or final seed, no call that changes
the seed, no read of the simulator's source. Four starts opened files of the sandbox (the 80 lines that run their code, and the scripting package) to find
how the truth is read; these files hold no truth and nothing of ours.
