"""Oracles for the RR benchmark.

* simulator.py  -- M2a: one run of the XDA-II MDP simulator (ground truth, stochastic)
* mdp_oracle.py -- M2a: batched, cached, multi-process evaluation + CLI
* analytic.py   -- M2b: exact transition probabilities (no simulation), deterministic
* constraints.py -- the three threshold sets v1/v2/v3 and the satisfaction checks
"""
