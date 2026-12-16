"""HalfKP, numbered as `rinsai-nnue`'s `features.rs` numbers it.

⚠️ A renumbering here that keeps `INPUT_DIM` trains networks the engine reads
with their inputs reassigned, without a word.
"""

import numpy as np

from rinsai_train.records import KING, SET, Records

SQUARES = 81
BOARD_KINDS = 9
HAND_SLOTS = int(SET.sum())
HAND_BASE = 2 * BOARD_KINDS * SQUARES
PIECE_INPUTS = HAND_BASE + 2 * HAND_SLOTS
INPUT_DIM = SQUARES * PIECE_INPUTS
MAX_ACTIVE = HAND_SLOTS

# Each kind code's board kind, or -1 for a king and for the codes no kind has.
_BOARD_KIND = np.array([-1, 0, 1, 2, 3, 4, 5, 7, -1, 4, 4, 4, 4, 6, 8, -1])

# One owner's hand slots: each hand kind's ordinals from 1, pawn to rook.
_SLOT_KIND = np.repeat(np.arange(len(SET)), SET)
_SLOT_ORDINAL = np.concatenate([np.arange(1, count + 1) for count in SET])
_HAND_OFFSET = np.concatenate([[0], np.cumsum(SET)[:-1]])


def _relative(perspective: int, square):
    """`square` (a column, `9 * (file - 1) + rank - 1`) as `perspective` sees
    it: Black's view is the board's own, White's is turned through 180°."""
    return square if perspective == 0 else SQUARES - 1 - square


def board_index(perspective: int, king, code, square):
    """The input of the piece with `code` on `square`, in the view of
    `perspective` (0 Black, 1 White), whose king stands on `king`; -1 for a
    king. Broadcasts over arrays, and refuses a king that is not an integer."""
    king = np.asarray(king).astype(np.int64, casting="same_kind")
    kind = np.asarray(code) & 15
    side = (np.asarray(code) >> 4) != perspective
    within = (side * BOARD_KINDS + _BOARD_KIND[kind]) * SQUARES + _relative(perspective, square)
    index = _relative(perspective, king) * PIECE_INPUTS + within
    return np.where(_BOARD_KIND[kind] < 0, -1, index)


def hand_index(perspective: int, king, owner, kind, ordinal):
    """The input of the `ordinal`-th piece, counting from 1, of hand kind
    `kind` (pawn 0 to rook 6) in `owner`'s hand, in the view of
    `perspective`, whose king stands on `king`; -1 past what a set holds.
    Broadcasts over arrays, and refuses a king that is not an integer."""
    king = np.asarray(king).astype(np.int64, casting="same_kind")
    kind = np.asarray(kind)
    ordinal = np.asarray(ordinal)
    side = np.asarray(owner) != perspective
    within = HAND_BASE + side * HAND_SLOTS + _HAND_OFFSET[kind] + ordinal - 1
    index = _relative(perspective, king) * PIECE_INPUTS + within
    return np.where((ordinal < 1) | (ordinal > SET[kind]), -1, index)


def halfkp(records: Records, perspective: int) -> np.ndarray:
    """Every record's active inputs in `perspective`'s view, int32
    (n, MAX_ACTIVE), in no particular order: a record holds one full set, so
    exactly that many are active."""
    board = records.board
    n = len(board)
    own_king = (board & 15 == KING) & (board >> 4 == perspective)
    if (own_king.sum(axis=1) != 1).any():
        raise ValueError(f"a record without exactly one king of colour {perspective}")
    king = own_king.argmax(axis=1)[:, None]

    on_board = board_index(perspective, king, board, np.arange(SQUARES))
    on_board_active = (board != 0) & (on_board >= 0)
    owner = np.arange(2)[None, :, None]
    in_hand = hand_index(perspective, king[:, :, None], owner, _SLOT_KIND, _SLOT_ORDINAL)
    in_hand_active = _SLOT_ORDINAL <= records.hands[:, :, _SLOT_KIND]

    candidates = np.concatenate([on_board, in_hand.reshape(n, 2 * HAND_SLOTS)], axis=1)
    active = np.concatenate([on_board_active, in_hand_active.reshape(n, 2 * HAND_SLOTS)], axis=1)
    if (active.sum(axis=1) != MAX_ACTIVE).any():
        raise ValueError("a record that is not one full set")
    return candidates[active].reshape(n, MAX_ACTIVE).astype(np.int32)
