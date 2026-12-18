# Steps behind the new crystals, the organisers' U-Net and the figures. Run in challenges/c1_20_atom_distances, with the data in place (scripts/learn.sh) and recipes.npz (scripts/varied_fits.sh).
W=../../outputs/1.20/example/STO_001/models/unet
for set in organisers drawn; do python example.py data $set; python example.py train $set 1; done           # organisers' U-Net, GPU: one crystal, varied crystals
for k in 0 1 3 6 8; do python cells.py gap $k $((k+1)) cells; done; CUDA_VISIBLE_DEVICES= python compare.py make cells/gap_*.npz   # new crystals: GPU with abTEM; the images on the CPU, whose random numbers give the images of results/
python compare.py nets gap varied=weights/unet_varied.pt learned=weights/unet.pt example=$W/organisers/seed1/model.pt example_varied=$W/drawn/seed1/model.pt
python compare.py fits gap 2 three atomap_start; python compare.py table gap; python training_range.py
python compare.py nets test example=$W/organisers/seed1/model.pt; python compare.py table test               # the 150 test images
python compare.py pushed 4; python compare.py nets pushed example=$W/organisers/seed1/model.pt; python pushed_share.py
for m in varied learned atomap_start three crystal; do python evaluate.py $m test 150 4; done; python distances.py test varied learned atomap_start three crystal
python figure.py test "varied=our network, varied crystals" "atomap_start=Atomap, started from our columns"; python figure_crystals.py
