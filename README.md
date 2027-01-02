# SWRL movie recommender

Ontology, rules and evaluation code for the paper

> G. B. F. Lima, P. R. de Souza and F. A. Durão, *Evaluating SWRL Rules for Ontology-Based Movie Recommendation: Selectivity, Bias and Ranking Quality* (manuscript).

The recommender describes users, movies, genres and ratings in an OWL ontology and derives recommendations with six SWRL rules. The evaluation compares the rules with random, popularity, content-based and item-based collaborative recommenders on MovieLens data.

## Contents

| File | What it is |
|---|---|
| `ontology/movie-recommender.owl` | Ontology (4 classes, 5 object properties, 2 data properties) and the six SWRL rules, in RDF/XML. It holds no data and opens in Protégé. |
| `build_ontology.py` | Writes the ontology file. |
| `experiment.py` | Runs the evaluation: top-10 quality, statistical tests, selectivity and bias-corrected lift of the rules. |
| `extra_checks.py` | Runs the robustness checks: lift in the temporal split, bias by aggregation, ties, larger ItemKNN neighborhoods, a common threshold for R3 and R4, the R5 condition, and reputation from training ratings only. |
| `verify_rules.py` | Checks that the matrix form of the rules in `experiment.py` infers the same facts as the Pellet reasoner. |
| `results/` | The numbers reported in the paper, as CSV. |

## Rules

Each rule recommends a movie that the user has not rated (`hasNotRated`) if it meets the condition. The property says that no rating is known, not that the user has not watched the movie.

| Rule | Condition |
|---|---|
| R1 | Same release year as a five-star movie |
| R2 | Shares a genre with a five-star movie |
| R3 | Shares a genre with a movie rated above 3.0 |
| R4 | Same release year as a movie rated above 3.0 |
| R5 | Released no later than a five-star movie |
| R6 | Released no earlier than a five-star movie |

## Data

The MovieLens datasets are not included; they have their own terms of use. `ml-100k` (and, optionally, `ml-1m`) is available from [GroupLens](https://grouplens.org/datasets/movielens/). For `ml-latest-small` the paper uses the release generated on October 17, 2016 (671 users, 9,125 movies, 100,004 ratings), in the copy distributed with the [LensKit toolkit](https://github.com/lenskit/lkpy). The current GroupLens release has different contents and gives different numbers. Put the folders in one directory, here called `DATA_DIR`.

## Running

```
pip install -r requirements.txt
python experiment.py DATA_DIR --out results_new
python extra_checks.py DATA_DIR --out results_new
python verify_rules.py DATA_DIR --dataset ML-100K --edge-cases
```

`experiment.py` and `extra_checks.py` use 10,000 permutations by default, which takes several minutes per dataset for the first and up to half an hour for the second. `--permutations 200` gives a quick check. Run `experiment.py` first: `extra_checks.py` reads the bias from its `rule_lift.csv`. `verify_rules.py` also needs Java. Ties between movies are broken at random, so repeated runs can differ in the third decimal place.

## License

The code is under the [MIT License](LICENSE). The ontology (`ontology/`) and the results (`results/`) are under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The MovieLens data are not part of this repository and keep their own terms.
