# Experimental mjlab selector

`initial.zip` is the transferred starting selector. `round_00.zip` is its first 128 decision-event samples in the gloved mjlab arena (24,400 physical controller ticks). It is a runnable experimental reference, not a claim of tactical improvement. GigaBrain remains frozen.

From the repository root, after the [setup](../../../docs/fighter.md):

```bash
uv run --project fighter --extra mjlab python -m fighter.demo \
  --policy fighter/checkpoints/mjlab_128/round_00.zip
```

Robot 1 uses the buttons; robot 2 uses this selector. The manifest preserves skill hashes, the parent checkpoint, training settings and backend. The two ZIP hashes are in `exported_checkpoints`. The GigaBrain and glove downloads are separate.
