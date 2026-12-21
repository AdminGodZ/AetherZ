#pragma once

#include "engine/board.hpp"
#include "engine/nnue/network.hpp"

#include <algorithm>
#include <array>
#include <bit>

namespace aetherz::nnue {

struct PieceSquare {
    Piece piece = Piece::None;
    int square = -1;
};

// The pieces a move takes off and puts on the board. Null moves change
// nothing.
struct DirtyMove {
    std::array<PieceSquare, 2> removed{};
    std::array<PieceSquare, 2> added{};
    int removed_count = 0;
    int added_count = 0;
};

// Bullet's Chess768 input: own pieces first, then the opponent's, each by
// piece type and square, with the board flipped vertically for Black.
[[nodiscard]] constexpr int feature_index(Color perspective, Piece piece, int square)
{
    const int side = piece_color(piece) == perspective ? 0 : 384;
    const int relative_square = perspective == Color::White ? square : square ^ 56;
    return side + piece_type_index(piece_type(piece)) * 64 + relative_square;
}

// Bullet's ChessBucketsMirrored flips each perspective independently.
// A king crossing the d/e boundary changes every feature, even if the
// bucket number stays the same.
struct KingView {
    int offset = 0;
    int flip = 0;

    bool operator==(const KingView&) const = default;

    [[nodiscard]] constexpr int index(Color perspective, Piece piece, int square) const
    {
        return offset + feature_index(perspective, piece, square ^ flip);
    }
};

[[nodiscard]] constexpr KingView king_view(Color perspective, int square)
{
    const int flip = file_of(square) >= 4 ? 7 : 0;
    const int relative = square ^ flip ^ (perspective == Color::White ? 0 : 56);
    constexpr std::array back_rank{0, 0, 1, 2};
    const int bucket = rank_of(relative) == 0 ? back_rank[file_of(relative)] : rank_of(relative) == 1 ? 3 : 4;
    return {.offset = bucket * input_size, .flip = flip};
}

// Bullet's MaterialCount<8> groups the non-king pieces four at a time.
[[nodiscard]] constexpr int material_bucket(Bitboard occupancy)
{
    return std::clamp((std::popcount(occupancy) - 2) / 4, 0, output_buckets - 1);
}

[[nodiscard]] DirtyMove dirty_move_from(const Board& board, const Board::UndoState& undo);

} // namespace aetherz::nnue
