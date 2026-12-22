# AMLSim portability data

Source: IBM/AMLSim, Apache-2.0, `https://github.com/IBM/AMLSim`.

File used: `sample/20K_fanin200cycle200.tgz`
SHA256: `f187bc5784223cdee137ac603164f7183fd58f114090f39e2a12543b6bf48319`

The archive contains 20,000 accounts (1,803 fraud), 120,558 transactions, 200 fan-in and 200
cycle typologies. To keep the ten-seed audit tractable, `src/amlsim.py` uses a deterministic
5,000-node induced subgraph containing all fraud accounts and 3,197 licit accounts
(`AMLSIM_LIMIT=5000`). Set `AMLSIM_LIMIT=0` to use the full sample.
