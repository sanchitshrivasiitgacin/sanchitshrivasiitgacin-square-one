# Square One Task 2 | Chess bot

**Sanchit Shrivastava** · Roll no. **260104094**

The tournament calls `get_move(fen)` in [bot.py](bot.py) with a standard chess position. It returns one legal move in UCI format, including the promotion letter when needed. It expects a position where the game is still in progress.

## How the bot chooses a move

The bot starts with a legal move in reserve. It searches one ply ahead, then two, and continues as time permits. One ply is one player's turn. If a deeper search runs out of time, the bot keeps the best move from the last completed search. The internal budget is 0.72 seconds to allow some margin under the one-second limit.

- **Search.** Negamax scores each position from the side to move. Alpha-beta pruning skips branches that cannot improve the choice. The bot tries promising captures, promotions and the previous round's best move early.
- **Tactics.** A capture can look good until the opponent takes the piece back. A bounded quiescence search follows captures, promotions and replies to check beyond the normal depth.
- **Evaluation.** The score combines material, central activity, development, pawn advancement and king safety. In endings, the bot rewards passed pawns and bringing the king into play. It prefers quicker checkmates.
- **History.** The bot can detect repetitions within a searched line. A single FEN does not contain the game's full move history, so the tournament runner handles official repetition draws.

## Dependencies and sources

The only direct dependency is [python-chess](https://python-chess.readthedocs.io/) for board state, legal moves and rule checks. The search runs locally in Python. It uses no external engine, opening book, position database or trained model. The evaluation uses hand-set values, so there are no training data or weights.

OpenAI ChatGPT assisted with writing and testing the search and evaluation code for this task. No third-party bot source code was copied into the submission.

## Quick check

From this directory with Python 3.11 and the dependency installed, run the following in Python.

```python
import chess
from bot import get_move

board = chess.Board()
for san in ["f3", "e5", "g4"]:
    board.push_san(san)
move = get_move(board.fen())
assert move == "d8h4"
board.push_uci(move)
assert board.is_checkmate()
```
