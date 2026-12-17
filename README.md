# CV keyword scoring: before and after a cosine-similarity fix

A small reproduction of a fix I made in a CV screening and ranking tool. The original tool screens real candidates, so its code and data stay private. This repo rebuilds the same problem and fix on **8 made-up CVs**. No real people or data.

![Before vs after](before_after.png)

## The problem

The tool gave a CV marks for each required keyword (Python, SQL, Power BI, Excel, statistics) whenever the word appeared anywhere in the text. A skills list, "interested in learning Python" or even a pet ball python all counted. Almost every CV scored full marks on the keyword criterion, so it couldn't tell candidates apart and skewed the overall ranking.

## The fix

For each keyword, the scorer:

1. Finds the CV sentences that mention the keyword.
2. Removes the keyword itself, so only its context is compared.
3. Turns each sentence and the role's requirement for that skill into TF-IDF vectors.
4. Takes the best cosine similarity and awards the marks only if it reaches a threshold (0.20 here).

So "Wrote SQL queries to extract and join customer data" earns the SQL marks, and "Skills: Python, SQL, Power BI…" doesn't.

## Result on the sample

| | Before | After |
|---|---|---|
| CVs scoring 100/100 on keywords | 8 of 8 | 2 of 8 |
| CVs matching the hand-labelled expected score | 2 of 8 | 8 of 8 |
| Lowest similarity for a real use / highest for a mention only | – | 0.32 / 0.06 |

## Run it

```bash
pip install -r requirements.txt
pytest -v                                    # repeatable check: 5 tests
jupyter notebook cv_keyword_scoring_demo.ipynb   # walkthrough with tables and chart
```

`test_cv_scoring.py` reproduces the bug (every CV gets 100 before the fix) and checks the fix: each CV gets marks for exactly the skills it shows real use of, CVs with no real skills score 0, the two strong CVs rank first, and the threshold sits well inside the gap between real uses and mentions.

## Files

- `data/sample_cvs.json`: role requirements, 8 fictional CVs and the expected skills for each
- `cv_scoring.py`: before and after scoring
- `test_cv_scoring.py`: pytest checks
- `cv_keyword_scoring_demo.ipynb`: walkthrough notebook (already run, outputs included)

## Limits

The threshold was set on this small sample; in real use it should be calibrated on a labelled set of CVs and re-checked when the requirements change. TF-IDF matches words, not meaning, so synonyms can be missed. Sentence embeddings would handle them better with the same threshold logic.
