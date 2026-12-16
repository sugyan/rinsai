import numpy as np
import pytest

from rinsai_train.features import (
    INPUT_DIM,
    MAX_ACTIVE,
    SQUARES,
    board_index,
    halfkp,
    hand_index,
)
from rinsai_train.records import RECORD_BYTES, SET, decode
from tests.support import square

BLACK, WHITE = 0, 1
PAWN, LANCE, KNIGHT, SILVER, GOLD, BISHOP, ROOK = range(1, 8)
PRO_BISHOP, PRO_ROOK = 13, 14


def test_every_positions_inputs_are_the_ones_rust_reads(small_records, evaluated):
    """Both views of every position of the small shard, from the decoded
    records, against `rinsai-nnue`'s `active_features` on the SFEN `dump`
    printed.

    Sabotage: leaving White's view unrotated turned this red; so did dropping
    the `- 1` in `hand_index`."""
    _, _, black, white = evaluated
    for perspective, expected in ((BLACK, black), (WHITE, white)):
        inputs = np.sort(halfkp(small_records, perspective), axis=1)
        np.testing.assert_array_equal(inputs, np.array(expected), err_msg=f"view {perspective}")
    assert inputs.shape == (len(small_records), MAX_ACTIVE)


def test_the_numbering_keeps_the_engines_pinned_inputs():
    """`features.rs`'s pinned inputs: one placement of each board kind and one
    ordinal of each hand kind, over both owners and both views.

    Sabotage: giving a promoted bishop a gold's inputs turned this red; so did
    numbering each board piece as the other owner's."""
    king = {BLACK: square("5i"), WHITE: square("4b")}
    for perspective, owner, kind, at, expected in [
        (BLACK, BLACK, PAWN, "2g", 67_511),
        (BLACK, BLACK, LANCE, "9c", 67_651),
        (BLACK, WHITE, KNIGHT, "7c", 68_443),
        (BLACK, WHITE, SILVER, "4f", 68_500),
        (WHITE, WHITE, GOLD, "6d", 80_124),
        (WHITE, WHITE, BISHOP, "3d", 80_232),
        (WHITE, BLACK, PRO_BISHOP, "8b", 80_999),
        (WHITE, BLACK, ROOK, "2h", 81_128),
        (WHITE, WHITE, PRO_ROOK, "9c", 80_422),
    ]:
        index = board_index(perspective, king[perspective], kind | owner << 4, square(at))
        assert index == expected, (perspective, owner, kind, at)
    for perspective, owner, kind, ordinal, expected in [
        (BLACK, BLACK, PAWN, 1, 68_954),
        (BLACK, BLACK, LANCE, 1, 68_972),
        (BLACK, WHITE, KNIGHT, 1, 69_014),
        (BLACK, WHITE, SILVER, 2, 69_019),
        (WHITE, WHITE, GOLD, 1, 81_256),
        (WHITE, BLACK, BISHOP, 1, 81_298),
        (WHITE, WHITE, ROOK, 2, 81_263),
    ]:
        index = hand_index(perspective, king[perspective], owner, kind - 1, ordinal)
        assert index == expected, (perspective, owner, kind, ordinal)


def test_the_inputs_number_every_piece_placement_exactly_once():
    """In both views, every input belongs to exactly one king square with one
    owner's piece of one board kind on one square, or with one owner's
    ordinal of one hand kind, and none is past `INPUT_DIM`.

    Sabotage: giving a promoted bishop a gold's inputs turned this red; so did
    dropping the `- 1` in `hand_index`."""
    representatives = np.array(
        [PAWN, LANCE, KNIGHT, SILVER, GOLD, BISHOP, PRO_BISHOP, ROOK, PRO_ROOK]
    )
    kings = np.arange(SQUARES)[:, None, None, None]
    owners = np.arange(2)[None, :, None, None]
    for perspective in (BLACK, WHITE):
        codes = representatives[None, None, :, None] | owners << 4
        on_board = board_index(perspective, kings, codes, np.arange(SQUARES))
        kinds = np.repeat(np.arange(7), SET)
        ordinals = np.concatenate([np.arange(1, count + 1) for count in SET])
        in_hand = hand_index(perspective, kings[:, :, 0], owners[:, :, 0], kinds, ordinals)
        hits = np.bincount(np.concatenate([on_board.ravel(), in_hand.ravel()]), minlength=INPUT_DIM)
        assert len(hits) == INPUT_DIM and (hits == 1).all(), f"view {perspective}"
    assert board_index(BLACK, 0, 8, 1) == -1, "a king is no input"
    assert hand_index(BLACK, 0, BLACK, 0, 19) == -1 and hand_index(BLACK, 0, BLACK, 6, 0) == -1


def test_an_empty_batch_has_no_inputs():
    """Catches a crash on zero records, which an empty shard decodes to.

    Sabotage: giving either hand reshape `-1` for its width turned this red."""
    records = decode(np.zeros((0, RECORD_BYTES), dtype=np.uint8))
    for perspective in (BLACK, WHITE):
        assert halfkp(records, perspective).shape == (0, MAX_ACTIVE)


@pytest.mark.parametrize("dtype", [np.uint8, np.int8, np.uint16, np.int16])
def test_a_narrow_king_numbers_as_a_wide_one(dtype: type):
    """Catches a king square held in a narrow integer type numbering as another
    input, or raising, in either function and either view.

    Sabotage: dropping the widening in either function turned every case red,
    as did widening in one view alone, each view of each function."""
    kings = np.arange(SQUARES)
    narrow = kings.astype(dtype)
    for perspective in (BLACK, WHITE):
        np.testing.assert_array_equal(
            board_index(perspective, narrow, PAWN, 10),
            board_index(perspective, kings, PAWN, 10),
            err_msg=f"board, view {perspective}",
        )
        np.testing.assert_array_equal(
            hand_index(perspective, narrow, BLACK, 0, 1),
            hand_index(perspective, kings, BLACK, 0, 1),
            err_msg=f"hand, view {perspective}",
        )


def test_a_king_that_is_not_an_integer_is_refused():
    """Catches a fraction or a string converted into a king square.

    Sabotage: converting the king to int64 again turned this red, in each
    function."""
    for king in (np.array([44.7]), "44"):
        with pytest.raises(TypeError):
            board_index(BLACK, king, PAWN, 10)
        with pytest.raises(TypeError):
            hand_index(BLACK, king, BLACK, 0, 1)
