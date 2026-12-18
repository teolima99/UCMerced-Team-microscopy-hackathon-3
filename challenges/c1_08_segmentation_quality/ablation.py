"""Does the ranking read quality, or the hand of the person who corrected? Groups of evidence removed one at a time."""
import numpy as np, rank
X0, N0 = rank.X.copy(), list(rank.names)
def use(keep):
    k = [N0.index(n) for n in keep]; rank.X = X0[:, :, k]; rank.names = keep; rank.G = (rank.X - rank.X.mean(1, keepdims=True)) / (rank.X.std((0, 1)) + 1e-9)
    return rank.trees("iou", 3)
rank.show("all", use(N0))
for g in ("agree", "edge", "shape", "inside"): rank.show("without " + g, use([n for n in N0 if not n.startswith(g)]))
rank.show("without shape and inside", use([n for n in N0 if n[:5] not in ("shape", "insid")]))
for g in ("shape", "inside"): rank.show("only " + g, use([n for n in N0 if n.startswith(g)]))
i = N0.index("inside_alone"); a = X0[:, :, i]; t = rank.truth
print("inside_alone: negative = its lone regions fit its own class. share < 0: proofread %.2f, models %.2f; has a lone region at all: %.2f, %.2f" % ((a[t] < 0).mean(), (a[~t] < 0).mean(), (a[t] != 0).mean(), (a[~t] != 0).mean()))
