# Committed PGO profile

This is the slot for the execution profile CI packages into every release.
With no profile here (and none in a local `build/pgo`), `tools/make_release.py`
warns and installs build the game at `-O1`. With one, the generated code and
the runtime compile at `-O2` guided by it (see `docs/pgo.md`).

## What goes here

After training (procedure in `docs/pgo.md`), leave the two files
`tools/pgo.py merge` produces in this folder:

- `pgo-v143.profdata` — the binary profile.
- `pgo-v143.json` — its record: the `recomp/` tree it was trained on and the
  digests of `cpu.h`, `simd.h` and `simd_fp.h`.

`make_release.py` looks here first and then in `build/pgo`; when both hold a
profile for the same version, the local `build/pgo` one wins. The committed
one is what ships in the release CI builds.

Note: the `.profdata` is binary and over 1 MiB; `tools/check_content.py` has a
narrow exemption for exactly `data/pgo/pgo-*.profdata` (the generated-code
marker is still checked). Getting it into the repository takes a normal git
push or the GitHub web upload: text snapshot tools cannot carry binaries.

## Validation

- When packaging, `make_release.py` warns if the record names another
  `recomp/` tree or a header digest differs: such a profile still works but
  silently loses the counts of the functions that changed. If it warns,
  retrain.
- Before trusting a profile, measure on scenes held out of the training, in
  counterbalanced pairs: it must win both pairs. A borrowed profile (for
  example upstream's, which ships inside their release zip) is only a bridge
  measured the same way; this fork's own functions stay unprofiled and
  compiled for size.

## When to retrain

- After a lifter/generator (`recomp/`) change that changes the generated C.
  Patch table changes (`recomp/patches-v143.txt`) touch only the patched
  functions and can wait for the next retrain.
- After a change to `runtime/cpu.h`, `runtime/simd.h` or `runtime/simd_fp.h`:
  their inline helpers become part of every lifted function and invalidate
  the profile as surely as a generator change.
- Before a release whose `make_release.py` run warns about the profile.
