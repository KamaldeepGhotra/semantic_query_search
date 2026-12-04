# Also changes ground truth score thresholds.
USE_BART = False
# Automatically set to True when running GUI.
GUI = False
# Extension A, Variant B (added): each processed item also gets a second, Gemma-independent check
# (data/scores/<task>.<SECOND_SCORER>.parquet). Items where the two disagree are "disputed": false in the
# lower bound, true in the upper bound. Off by default; plain ThalamusDB is unchanged when False.
VARIANT_B = False
SECOND_SCORER = "sst2"
# Added: fixes to the authors' code that Variant B needs (stop condition, exact AVG bounds). Off by default
# so plain ThalamusDB is unchanged; replay_bounds.py turns it on with --variant-b or --fixes.
FIXES = False
