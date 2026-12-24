# Technical Debt

Open items only. Fixed items are in the git history of this file.

## High sacred direction overlap only prints a warning

**File:** `src/bruno/phases/direction_extraction.py`

When the mean overlap is above `sacred_overlap_threshold`, the run prints a warning and continues. Protecting the sacred directions then removes much of the refusal direction, so the run can finish with little effect.

**Fix:** Stop the run, with an option to continue anyway.

## `use_mpoa` is passed through many methods

**File:** `src/bruno/model.py`

Eight methods of `Model` take `use_mpoa` as a parameter. A new ablation method has to add it too.

**Fix:** Use a configuration object or a class attribute.

## Trial ranges do not use the constants

**File:** `src/bruno/main.py`

The ranges for `max_weight` (0.8 to 1.5) and `min_weight` (0.0 to 1.0) are written into the code. The same values are in `Ablation` in `constants.py`, so changing them there has no effect. The code also looks for `LayerPos.MAX_WEIGHT_MIN_FRAC`, which does not exist.

**Fix:** Use the `Ablation` constants.

## No `--config` option

**File:** `src/bruno/config.py`

`config.toml` is read only from the current folder. If it is not there, the run logs that and uses the defaults.

**Fix:** Add an option that takes the path of the config file.
