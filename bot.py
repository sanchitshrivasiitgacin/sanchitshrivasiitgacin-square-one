"""Square One task 2. Offline standard chess, one FEN in and one UCI move out."""

from time import perf_counter
import chess

BUDGET = 0.72  # seconds, leaving margin for the tournament runner
MATE = 100_000
INF = 1_000_000
# Indexed by piece type only, in centipawns. No stored positions or moves.
VALUE = (0, 100, 320, 335, 510, 930, 0)
CENTER = chess.BB_CENTER
INNER = ((chess.BB_FILES[2] | chess.BB_FILES[3] | chess.BB_FILES[4] | chess.BB_FILES[5])
         & (chess.BB_RANK_3 | chess.BB_RANK_4 | chess.BB_RANK_5 | chess.BB_RANK_6))
RIM = chess.BB_FILE_A | chess.BB_FILE_H | chess.BB_BACKRANKS


def side_score(board, color, ending):
    """Material, development, central activity, pawn progress and king safety."""
    own = board.occupied_co[color]
    pawns = board.pawns & own
    knights = board.knights & own
    bishops = board.bishops & own
    rooks = board.rooks & own
    queens = board.queens & own
    king = board.king(color)
    home = chess.BB_RANK_1 if color else chess.BB_RANK_8

    score = (100 * pawns.bit_count() + 320 * knights.bit_count()
             + 335 * bishops.bit_count() + 510 * rooks.bit_count()
             + 930 * queens.bit_count())
    if bishops.bit_count() >= 2:
        score += 32
    score += 17 * (knights & INNER).bit_count() - 22 * (knights & RIM).bit_count()
    score += 10 * (bishops & INNER).bit_count()
    score += 12 * (pawns & INNER).bit_count() + 23 * (pawns & CENTER).bit_count()

    # Mirror Black's pawns so both sides advance towards rank eight.
    up = pawns if color else chess.flip_vertical(pawns)
    score += (8 * (up & chess.BB_RANK_5).bit_count()
              + 30 * (up & chess.BB_RANK_6).bit_count()
              + 85 * (up & chess.BB_RANK_7).bit_count())
    score += 22 * (rooks & (chess.BB_RANK_7 if color else chess.BB_RANK_2)).bit_count()
    if ending:
        score -= 6 * chess.square_distance(king, chess.D4 if color else chess.D5)
        # Reward passed pawns more strongly as they approach promotion.
        enemy = board.pawns & ~own
        for sq in chess.scan_forward(pawns):
            file = chess.square_file(sq)
            files = chess.BB_FILES[file]
            if file > 0:
                files |= chess.BB_FILES[file - 1]
            if file < 7:
                files |= chess.BB_FILES[file + 1]
            rank = chess.square_rank(sq)
            ahead = (-1 << (8 * (rank + 1))) if color else ((1 << (8 * rank)) - 1)
            progress = rank if color else 7 - rank
            if not (enemy & files & ahead):
                score += 4 * progress * progress
            else:
                score += 5 * progress
    else:
        score -= 19 * ((knights | bishops) & home).bit_count()
        if (board.kings & own & home) and chess.square_file(king) in (1, 2, 6):
            score += 35
        elif board.has_castling_rights(color):
            score += 14
        score += 10 * (chess.BB_KING_ATTACKS[king] & pawns).bit_count()
    return score


def evaluate(board):
    ending = (board.queens.bit_count() * 4 + board.rooks.bit_count() * 2
              + (board.knights | board.bishops).bit_count()) <= 5
    score = side_score(board, chess.WHITE, ending) - side_score(board, chess.BLACK, ending)
    if ending and abs(score) > 280:
        # In a winning ending, bring the kings closer and drive the weaker king out.
        winner = score > 0
        strong, weak = board.king(winner), board.king(not winner)
        x, y = chess.square_file(weak), chess.square_rank(weak)
        edge_distance = min(x, 7 - x, y, 7 - y)
        bonus = 22 * (3 - edge_distance) + 12 * (7 - chess.square_distance(strong, weak))
        score += bonus if winner else -bonus
    return score if board.turn else -score


class TimeUp(Exception):
    pass


class Search:
    """A fresh search for each call. All ordering hints expire when the call ends."""

    def __init__(self, board, deadline):
        self.board = board
        self.deadline = deadline
        self.killers = [None] * 40  # one quiet cutoff move per search depth

    def check_time(self):
        if perf_counter() >= self.deadline:
            raise TimeUp

    def priority(self, move, ply):
        b = self.board
        piece = b.piece_type_at(move.from_square)
        victim = b.piece_type_at(move.to_square)
        score = 0
        if move.promotion:
            score += 20_000 + VALUE[move.promotion]
        if victim or b.is_en_passant(move):
            return score + 10_000 + 10 * VALUE[victim or chess.PAWN] - VALUE[piece]
        if move == self.killers[ply]:
            score += 4_000
        if b.is_castling(move):
            score += 500
        if piece in (chess.KNIGHT, chess.BISHOP):
            score += 25
        target = chess.BB_SQUARES[move.to_square]
        if target & CENTER:
            score += 45
        elif target & INNER:
            score += 15
        return score

    def search(self, depth, alpha, beta, ply):
        """Negamax with alpha-beta pruning and a bounded tactical extension."""
        self.check_time()
        b = self.board
        checked = b.is_check()
        if b.is_insufficient_material():
            return 0
        if b.halfmove_clock >= 100:
            return -MATE + ply if b.is_checkmate() else 0
        if depth > 0 and b.halfmove_clock >= 4 and b.is_repetition(2):
            # Discourage cycles inside this line. FEN has no earlier move history.
            return 0

        if depth <= 0 and not checked:
            if not any(b.generate_legal_moves()):
                return 0  # stalemate
            best = evaluate(b)
            if best >= beta or depth <= -5:
                return best
            alpha = max(alpha, best)
            # Search captures (including en passant) and quiet pawn promotions.
            targets = b.occupied_co[not b.turn] | chess.BB_BACKRANKS
            if b.ep_square is not None:
                targets |= chess.BB_SQUARES[b.ep_square]
            moves = [m for m in b.generate_legal_moves(to_mask=targets)
                     if m.promotion or b.is_capture(m)]
        else:
            moves = list(b.legal_moves)
            if not moves:
                return -MATE + ply if checked else 0
            if depth <= -6:
                return evaluate(b)
            best = -INF

        moves.sort(key=lambda m: self.priority(m, ply), reverse=True)
        for move in moves:
            self.check_time()
            b.push(move)
            try:
                score = -self.search(depth - 1, -beta, -alpha, ply + 1)
            finally:
                b.pop()
            best = max(best, score)
            alpha = max(alpha, score)
            if alpha >= beta:
                if depth > 0 and not move.promotion and not b.is_capture(move):
                    self.killers[ply] = move
                break
        return best

    def choose(self, moves):
        b = self.board
        moves.sort(key=lambda m: self.priority(m, 0), reverse=True)
        answer = moves[0]
        try:
            for depth in range(1, 17):
                best = -INF
                candidate = answer
                for move in moves:
                    self.check_time()
                    b.push(move)
                    try:
                        if depth == 1 and b.is_checkmate():
                            return move
                        score = -self.search(depth - 1, -INF, -best, 1)
                    finally:
                        b.pop()
                    if score > best:
                        best, candidate = score, move
                # Only use fully completed rounds, starting the next with their winner.
                answer = candidate
                if best >= MATE - 30:
                    break
                moves.remove(answer)
                moves.insert(0, answer)
        except TimeUp:
            pass
        return answer


def get_move(fen: str) -> str:
    """Return exactly one legal UCI move. Terminal positions have no legal move."""
    deadline = perf_counter() + BUDGET
    board = chess.Board(fen)
    moves = list(board.legal_moves)
    if not moves:
        return "0000"  # terminal only, the tournament stops before calling here
    if len(moves) == 1:
        return moves[0].uci()
    return Search(board, deadline).choose(moves).uci()
