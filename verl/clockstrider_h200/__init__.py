"""Opt-in H200 training hooks.

Pass an existing synchronous worker step to meter.invoke after verifying
device ownership, unlocked state and the registered workload. Record local
completion cuts and post the Boost release inside that step. Reduce complete
rank evidence at the original join using block.Block. A failed or partial
window stops the block. Importing this package leaves trainer defaults intact.
The hooks have CPU contract coverage. GPU operation and end-to-end training
require separate validation in the target environment.
"""
