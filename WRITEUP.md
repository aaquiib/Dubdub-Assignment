# A crossword engine that learns: one-page summary

> DRAFT. Items marked TODO wait for learning rounds 3-5, the final puzzles and the comparison.

**How it works.** An LLM suggests answers from 12 Guardian articles. Code picks the mix of words
and builds the grid, then the LLM writes and reviews 8 clues. Three personas play. The creator
updates one small file, `creator_state.json`, and uses it for the next puzzle.

**How it improves itself.** Two things change after each round:
1. *What is hard.* A five-number logistic model, refitted on every word played so far, estimates the
   chance of solving a word from where the answer appeared (headline or article text, own topic or
   another) and how direct the clue is. Code then picks the mix most likely to give everyone 5 or 6.
2. *How to write clues.* The LLM reads the wrong guesses and rewrites a list of up to six rules.

**Key choices**
- *Groq, `gpt-oss-120b` to create and `gpt-oss-20b` to play.* The player is smaller on purpose, so it
  leans on what it read and less on general knowledge.
- *Plain code for the grid, the word mix and all exact checks.* LLMs are unreliable at letters and counting.
- *The Guardian API* gives full text for past dates, with topics and publication dates.

**What I rejected**
- *Testing a puzzle on the player before release.* That is retrying until it passes, not learning.
- *Fine-tuning.* Five rounds give only 120 results.
- *Letting an LLM decide the difficulty.* It would be hard to inspect, and would overreact to one round.
- *LangChain or LangGraph.* The loop is a short Python function.

**What the creator learned.** After round 1 (3, 4 and 2 solved) it judged that words found only inside
articles were too hard and moved to headline words. Round 2 gave 5, 5 and 5. TODO: rounds 3-5.

**Did it improve?** TODO. Different days have different news, so rising scores alone prove little. The
test is the same code with and without what it learned, on the same three unseen days.

**Where the player is unlike a real person**
- It never forgets a headline, and it has just read the exact 12 articles the puzzle was made from.
- It is told at once whether a guess is right, and goes over the clues only twice.
- It miscounts letters, which people rarely do. Words that do not fit are left blank.
- It may know some answers from training, whatever it read that day.

**Limits of this test.** I fixed bugs in the player while replaying the 23 December puzzle, then locked it
and restarted from round 1. Scores also vary when the same puzzle is replayed, so small differences mean little.
