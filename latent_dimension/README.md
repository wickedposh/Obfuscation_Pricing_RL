# Latent dimension: follow-up experiments

How many latent dimensions does a world model of the pricing game need, and for what?
The game is `hetero_dynamic.py`, unaltered. Run with a Python that has numpy and torch.

1. `collect.py SEED` for seeds 0-4 (about 25 s each). Saves each run's trajectory and the producer's belief to `data/` (ignored by git).
2. `correlation.py`: correlation of price with the hazard rate and with 1/hazard.
3. `next_price_inputs.py SIM`: next-price prediction from price only, hazard only, or both.
4. `trajectory.py L TASK INPUT`, e.g. `trajectory.py 20 x10 xh`: latent-dimension sweep when the target is a trajectory of future prices.
5. `belief.py lat` / `belief.py ceil`: how much of the producer's belief the latent carries; the full belief as input.
6. `hazard_slope.py`: does adding the slope and curvature of the hazard rate close the gap to the full belief?
7. `hazard_dim_sweep.py`: latent-dimension sweep with the hazard derivatives as input.

Scripts 4-7 train on runs 0-2, choose the epoch on run 3 and report test error on run 4.

## Main results (test MSE, standardised)

| Latent dimension | Next price | Next 10 prices |
|---|---|---|
| 1 | 0.208 | 0.492 |
| 2 | 0.198 | 0.456 |
| 4 | 0.198 | 0.449 |

One dimension is enough for the next price; a second clearly helps for a trajectory. The second dimension is not the hazard rate: with the hazard's slope and curvature as input, a two-dimensional model reaches 0.457 for the next ten prices, about the same as twenty steps of history.
