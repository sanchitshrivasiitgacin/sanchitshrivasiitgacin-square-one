# Square One | Chess Elo Prediction

**Sanchit Shrivastava** · Roll no. **260104094** · [@sanchitshrivasiitgacin](https://github.com/sanchitshrivasiitgacin)

For Task 1, I used the moves from each game to predict the Elo ratings of both players. My final submission combined 70% CatBoost and 30% LightGBM and scored **207.20683 MAE** on the public Kaggle leaderboard.

## How I used the moves

One of the first things I noticed was that over 14,000 training rows had no move count, even though the moves were right there in `moves_uci`. I divided the number of individual turns by two and rounded up when White played the last move. I checked this against the available move counts and got a match in 99% of cases.

I then replayed the games with python-chess. I tested the code on game `42940` first. White captured 11 pieces and gave no checks. Black captured 7 pieces, gave 4 checks and castled on move 20. White won, but the last position wasn't checkmate. That’s a good example of why I left missing results as `unknown` whenever the board alone couldn't tell me the outcome.

Replaying the moves helped me recover 42,570 missing results in training and 1,368 in the test set. I also tracked the opening moves, early knight and bishop activity, castling, and the material left on the board. Test games averaged 45 moves compared with 39 in training, so I counted how often each player captured a piece or gave check per turn.

## Cleaning the ratings

After standardising results and time controls, I merged repeated game IDs. That left 142,634 games from 144,134 training rows.

Most ratings fell between 800 and 1800. The only values outside that range were `-1`, `0`, `100` and `9999`, so I treated those as missing. For ratings like `1500?`, I kept the number and left the provisional flag out of the model inputs.

I trained separate models for White and Black. That way, if only White’s rating was missing, I could still use the game to train Black’s model.

## Results

I kept identical move sequences together when splitting the games into 114,107 for training and 28,527 for validation. I used a random seed of 42 and compared models by mean absolute error (MAE) in Elo points. Lower is better.

| Model | Validation MAE | Kaggle public MAE |
| --- | ---: | ---: |
| Median rating | 248.115 | — |
| Linear regression | 212.616 | — |
| Random forest | 206.612 | — |
| LightGBM | 197.9418 | 207.47839 |
| CatBoost | 197.1430 | — |
| 70% CatBoost + 30% LightGBM | **196.9484** | **207.20683** |

I tried 11 combinations of CatBoost and LightGBM on the same validation split. The 70/30 blend came out just 0.19 Elo points ahead of CatBoost alone. Since I used that split to choose the weights, the validation score is a tuning estimate.

## Running the notebook

1. Open [task1/solution.ipynb](task1/solution.ipynb) in Kaggle and attach the IITG.ai Square One competition data. The notebook reads `train.csv`, `test.csv` and `sample_submission.csv` from `/kaggle/input/competitions/iitg-ai-square-one-chess-elo-prediction/`.
2. Check the package versions in [task1/requirements.txt](task1/requirements.txt). Enable internet access if the notebook needs to install python-chess.
3. Run all cells in order. The notebook saves the first LightGBM predictions as `lightgbm_backup.csv` and writes the final blend to `/kaggle/working/submission.csv`.

The final [task1/submission.csv](task1/submission.csv) has 14,732 predictions for 7,366 games. The notebook checks that the IDs follow the sample file’s order and that every prediction is finite.
