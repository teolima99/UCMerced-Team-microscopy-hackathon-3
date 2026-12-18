# 2.6 Descriptors learned from atomic images

> **In one sentence:** can a network learn, from images alone, the few numbers that describe a material, as well as textbook descriptors do? Almost: it tells two close materials apart in 75.6 % of cases, against 77.3 % for physics descriptors on the same images and 81.2 % for the best possible test.
> A much simpler method, inverse Ising, also reaches 75.6 %, but it is told where every atom is and the form of the law that made the images. The network is told neither, but it needs training: 10,000 simulated materials of the same kind, with the same kind of blur and noise. Inverse Ising and the physics descriptors need none.

| | |
|---|---|
| Status | Partly solved: works on simulations, close to the physics descriptors, not better. No real image tried; on real images our training rule should not be used as it is (our reading, see the microscopist's answer below) |
| Data | Our own simulated images (Ising model); the challenge gives no dataset |
| Checked by a microscopist of the team | Two regions of one real image share drift, tip state and noise. Our reading: they are not independent, and a network trained on such pairs may learn the state of the microscope instead of the material |
| Please check first | Can you scan the same material twice, with another drift, tip state and noise? Training on real images would need such pairs |

## The problem
A *descriptor* is a short list of numbers that replaces an image, for example how often neighbouring atoms are equal. Today a physicist chooses it, knowing the lattice and its symmetry. A method that finds it alone could be used on a new material.

Our test material is the *Ising model*: a square lattice with two kinds of atom (bright and dark). K1 says how strongly nearest neighbours prefer to be equal, K2 the same for diagonal neighbours. *Symmetry* means that a rotated, mirrored or shifted image describes the same material.

![Simulated images](examples.png)
*Examples, each with its own blur and noise. The second and third are a pair like those of the test: the question is which material each image comes from.*

## What we did
1. Simulate two materials: a square one (K1, K2) and one where the x and y directions differ (Kx, Ky), so that a 90° rotation is not a symmetry.
2. Train a small network that gives 32 numbers per image. Rule: two separate regions of one sample must give similar numbers, different samples different ones. No parameters, atom positions or symmetries are given. Each of the two kinds of material has its own training.
3. Compare with textbook descriptors and with *inverse Ising*: predict each atom from its 24 neighbours by logistic regression and use the weights as descriptor. This is the law of the simulator itself; only the symmetry and the range are left open.

Translation is partly built in: the network slides over the image and averages.

## Results
Forty pairs of close materials, 200 images each. A linear classifier learns from half of the images and names the other half. 0.5 is chance, higher is better; the standard error is 0.01-0.02, smaller for differences.

| Descriptor | Uses | Square material | x and y different |
|---|---|---|---|
| Best possible (couplings known) | true atoms | 0.812 | 0.734 |
| Bond energies along x, y, diagonal | true atoms | 0.812 | 0.726 |
| Organisers' 12 local patterns | true atoms | 0.796 | 0.655 |
| Nearest-neighbour energy alone | true atoms | 0.754 | 0.669 |
| All isotropic physics descriptors | image | 0.773 | 0.641 |
| Inverse Ising | image | 0.756 | 0.682 |
| **Learned network** (mean of 3 trainings) | image | **0.756** | **0.691** |
| Organisers' k-means on image windows | image | 0.704 | 0.627 |
| Principal components of the spectrum | image | 0.652 | 0.592 |
| Same network, untrained | image | 0.505 | 0.505 |

![Accuracy and symmetry](fig.png)
*Left and centre: the table with error bars. Right: accuracy when the test images are transformed. Points that stay at the level of "none" mean that the network treats the change as a symmetry. Look at the rotation: the network rejects it only for the material where it is wrong.*

- **The network is 0.017 ± 0.005 below physics descriptors** read from the same images, on the material for which they were designed. With a simpler reading of the atoms, tried later, physics gets 0.780.
- **Where the assumed symmetry is wrong, it is 0.050 ± 0.010 above them.** But an expert who knows that x and y differ gets 0.676 from the same images: the network's lead, 0.014 ± 0.013, is then not proven. With the true atoms the expert gets 0.726.
- **Inverse Ising equals the network** on the square material and is 0.009 ± 0.004 below it on the other. Where the atom positions and the form of the law are known, the simple method is the better choice.
- **New physics:** trained only with K2 = 0 (one training), the network still reaches 0.741 on materials with K2. The nearest-neighbour energy, the textbook descriptor for K2 = 0, gets 0.754, but from the true atoms. The network comes close and is not better (-0.013 ± 0.012).

## Why we believe it
- The simulation agrees with Onsager's exact energy within 0.003 at K2 = 0.
- No training sample lies close to the middle of a test pair, and the settings were fixed before any test result.
- A change that is not a symmetry (every second atom inverted) drops the accuracy to 0.54, as it should.
- We tried to break it with worse images. The network (0.692) first looked far better than physics (0.572). The cause was our atom reader, which gave up. With a better reader physics gets 0.711, so we do **not** claim robustness to bad images.

## Limits and open doubts
- **One symmetry is not learned.** Exchanging bright and dark should change nothing. In the ordered phase, a classifier trained on mostly bright samples scores 0.69 on bright ones and 0.51 (chance) on dark ones. Imposing the symmetry in training did not cure it (0.57). Our full set of physics descriptors fails in the same way (0.74 and 0.50), because it contains the mean brightness; the correlation function alone passes (0.72 and 0.73). Figure panel 3 hides this, because its classifier sees both signs.
- **The 32 numbers are not exactly invariant.** A symmetry operation moves them by 0.3-0.5 of the (squared) distance between two samples of one material.
- **Is the bright/dark exchange a symmetry of a real alloy?** In FeSeTe the two are different elements and the composition is fixed; our atoms change kind freely.
- **Two regions of one image are not independent.** Our simulation gives each region its own blur and noise. In a real image drift, tip state and noise are shared, says a microscopist of the team. What follows is our reading. Training pairs should come from two separate images of the same material; in the simulation this works as well (0.757 on the square material, one training on pairs of separate samples, against 0.756), but someone must then say which images show the same material. And crops of one image must not be split between learning and test, or counted as separate samples.
- **The comparison is uneven in both directions.** The methods that read atoms get the lattice spacing and offset for free. The network learned from images with exactly the blur, noise and range of couplings of the test; a real microscope would differ.
- **Order.** Deep in the ordered phase some domain walls remain (energy 0.987 against 0.993 from an ordered start). Real alloys are often quenched; does it matter?
- **Cost.** 4.1 ms per image on one CPU core, against 0.2 ms for physics descriptors (atom reading included).

## How to run it
Python with PyTorch, scikit-learn, scipy and matplotlib. Set `C206_DATA` to a folder for the data, then in this folder `bash run.sh` on a GPU: simulation, 11 trainings, tables and figure. `parallel_job.sh` does the same with four trainings at a time: 41 minutes on one large GPU.

Checked for this page: `python figure.py` (from the saved `results_*.json`) and `C206_DEVICE=cpu python examples.py`, a few seconds each; the numbers above were recomputed from the saved files. Simulation and training were not repeated.

## Use of AI
The code, the analyses and the write-ups were written with an AI coding assistant (Claude Opus 5.5, Anthropic), directed by the team; the team set the goals, reviewed the results and approved the write-ups.

## Sources
- Baseline: the organisers' [notebook](https://github.com/pycroscopy/IMC21-Workshop/blob/main/notebooks/13_00_Knowledge_Extraction_FeSeTe.ipynb).
- The training principle is not ours: [Gökmen et al. 2021](https://arxiv.org/abs/2101.11633) used the same loss on Ising spins. Ours starts from noisy images and tests how well close materials are separated.
- Inverse Ising: [Aurell and Ekeberg 2012](https://arxiv.org/abs/1107.3536).

## Licence and public version
Our code: MIT. Data and images of others keep the licence of their owners: see [NOTICE.md](../../NOTICE.md).
