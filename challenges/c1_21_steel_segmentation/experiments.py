"""Every configuration that was tried, in order. The reasons and the results are in agent_log.md."""
B0 = dict(model="plain", loss="ce", augment="", lr=1e-3, epochs=100)  # flips and quarter turns are always on
PRE = dict(B0, model="Unet", encoder="se_resnext50_32x4d", weights="micronet", lr=1e-3, encoder_lr=0.2)
CONFIGS = {
    "B0": B0,
    "P1_micronet": PRE,
    "P2_dice": dict(B0, loss="ce+dice"),
    "P3_augment": dict(B0, augment="geometry+contrast"),
    "P4_both_tta": dict(PRE, augment="geometry+contrast", tta=True),
    "P5_plain_tta": dict(B0, augment="geometry+contrast", tta=True),
}
for name in ("B0", "P4_both_tta"):  # the same two on the second split
    CONFIGS[name + "_split2"] = dict(CONFIGS[name], split="_2")
    CONFIGS[name + "_pairs"] = dict(CONFIGS[name], split="_3")
