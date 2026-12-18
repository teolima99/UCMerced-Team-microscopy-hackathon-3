# 1.8 Notes: details left out of the README

## If a corrected version is among the candidates
If a corrected version is among the four candidates, an easier task, the trees put it first in 89 % of the cases (80 to 96 % by batch), agreement in 27 % and chance in 25 %. The automatic versions share errors, so the corrected one looks like the odd one out.
Do not expect this number in real use. Part of it may be recognising smooth borders drawn by hand: the shape measures alone give 58 %.

## Similar work
Others take the same route: a network that gives a quality score and an error map for brain and heart scans ([Qiu et al. 2025](https://arxiv.org/abs/2412.07156)), and one that estimates the score of cell segmentations, learned from damaged masks ([Arbelle et al. 2019](https://arxiv.org/abs/1904.08503)). Data and metrics differ, so their numbers cannot be set beside ours.

## Other points
- Five random starts of the trees give 66 to 69 % for the best one first.
- The variant of the trees was chosen on the same seven batches with all four candidates (the others gave 85 to 88 % there), then used unchanged for the main table. A small optimism may remain.
- The wrong area is small (0.55 % of the pixels), and the map was tested on 4000 random pixels per candidate.
- The best and the second candidate differ by only 0.008 in overlap (median): a wrong first place often costs little.
- For the two sets not done, a route with very few annotated images: [Cosarinsky et al.](https://arxiv.org/abs/2503.04522) (partly read).
