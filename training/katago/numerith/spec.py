"""Game constants for running KataGo's trainer on shuyi (numerith).

Everything here is the *shape* of the game, never a training choice.  The point
of vendoring KataGo is that the training choices stay upstream, so this module
deliberately holds no loss weights, no learning rates and no head widths.
"""
POS_LEN = 9
NUM_CELLS = POS_LEN * POS_LEN            # 81
NUMBERS = 9                              # each cell takes a stone numbered 1..9
POLICY_PER_CELL = 9
POLICY_LEN = NUM_CELLS * POLICY_PER_CELL + 1   # 729 + the trailing pass slot

# KataGo v15 feature widths (model_pytorch.Model hardcodes 22 and 19).
NUM_BIN_FEATURES = 22
NUM_GLOBAL_FEATURES = 19

# globalTargetsNC is 80 channels wide; the loss reads these indices
# (metrics_pytorch.metrics_dict_batchwise_single_heads_output).
GT_VALUE_MAIN = 0            # [0:3] = win, loss, noresult of the final result
GT_SCOREMEAN = 3             # final margin, side to move's perspective
GT_TD_START = 4              # three auxiliary horizons, 4 channels each
GT_LEAD = 21
GT_VARIANCE_TIME = 22
GT_WEIGHT_TD = 24            # loss weight is 1 - this
GT_WEIGHT_GLOBAL = 25
GT_WEIGHT_POLICY_PLAYER = 26
GT_WEIGHT_OWNERSHIP = 27
GT_WEIGHT_POLICY_OPPONENT = 28
GT_WEIGHT_LEAD = 29
GT_WEIGHT_FUTUREPOS = 33
GT_WEIGHT_SCORING = 34
GT_WEIGHT_VALUE = 35         # loss weight is 1 - this
NUM_GLOBAL_TARGETS = 80

# Score belief: bins cover +-(area + EXTRA_SCORE_DISTR_RADIUS), so a 9x9 game
# needs 2 * (81 + 60) = 282 logits; bin index = score + SCOREBELIEF_MID.
EXTRA_SCORE_DISTR_RADIUS = 60
SCOREBELIEF_MID = NUM_CELLS + EXTRA_SCORE_DISTR_RADIUS
SCOREBELIEF_LEN = 2 * SCOREBELIEF_MID

# valueTargetsNCHW channels, per metrics_pytorch.
VT_OWNERSHIP = 0
VT_SEKI = 1
VT_FUTUREPOS = 2             # 2 channels
VT_SCORING = 4
NUM_VALUE_TARGET_CHANNELS = 5

# Our own data format (SYSELF4) and the KataGo side differ on the value scale:
# KataGo stores the score distribution as integer percent, the loss divides by 100.
SCORE_DISTR_SCALE = 100
