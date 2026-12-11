# Runtime source manifests

BFIC expects its runtime dependencies under `<state_root>/manifests/opt_glue_pair_label50c200_20261205/`.

This directory publishes the five files used by the formal run rather than the larger historical runtime folder. The critical scorer and configuration identities are preserved byte for byte.

| File | SHA-256 |
| --- | --- |
| `acl_table1_tasks.py` | `bcc3c9e2a83c6161b3c43ceafdea82c1640524b862531fe6c667c7a331d5ae0e` |
| `opt_glue_clients200.json` | `f19eee2dfb0e360b482e843fcf257c2e73416035314b77e9bac3f4d88a474d14` |
| `opt_sst2_fedmezo_10c500.py` | `1b8abe04f3a3c6483ea327b27e887aadf0379226500d242170d473e5697cd538` |
| `zo_cuda_directions.py` | `ee285f481fb51ae733180a4fa14a2327e0e9b29875e1aa1b68004f86767ca694` |
| `zo_native_shared.py` | `9d5deb451568198bf66afa65d67acb06f5111d2622e2d4d5472666cf6f8fa2d7` |

Copy this directory to the matching path under the experiment state root before running BFIC. The local `SHA256SUMS` verifies all five files.
