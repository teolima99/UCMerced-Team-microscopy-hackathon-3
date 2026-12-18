`find_particles`: MgO / Au / ZnO powder, 20 kx at the start. Parameters `size_nm=[min, max]` (equivalent diameter)
and `aspect=[min, max]` (round particles or needles). Return `{"positions_nm": [[x, y], ...]}` in stage coordinates
for the matching particles within 3 um of the start position. Pass: F1 >= 0.6, a match is within half a diameter + 5 nm.
