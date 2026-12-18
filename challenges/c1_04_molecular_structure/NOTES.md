# 1.4 Notes: checks for a mistake of ours

| Suspect | Check | Outcome |
|---|---|---|
| Contrast sign | grey scale of PTCDA reversed | worse (0.67 against 0.82): the sign is right |
| Image size | pixel sizes read from the files; images resized from 0.8 to 1.1 | not the cause: 2 to 5 series are named instead of 3, some with another name, and the rings never add more than 0.02 to the outline |
| Tip range | TOAT simulated 1 Å closer | same best score, 0.715 |
| Structures | PTCDA with its full true structure | 0.913 on the first six images, above all 14 bare cores (best 0.820): the simulation is usable when the right structure is in the list |
| Core step | simulated PTCDA, 8 cases | perylene found in 5 of 8, tetracene in 3: **the step itself is weak** |

## Meteorite: the twelve refused series

| Series | Best core: score (outline) | Answer |
|---|---|---|
| 00, 02b, 06, 11-b | 0.43-0.60 (0.46-0.61) | refused |
| 03, 07, 09-b, 10, 11-a | 0.63-0.74 (0.65-0.76) | refused |
| 01, 05, 09-a | 0.88-0.90 (0.89-0.91) | refused, just below the limit |
