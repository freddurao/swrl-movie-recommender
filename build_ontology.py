"""Writes ontology/movie-recommender.owl: the classes, properties and six SWRL rules of the paper, without data."""
import os
import owlready2 as ow

IRI = 'https://github.com/freddurao/swrl-movie-recommender/ontology/movie-recommender.owl'
BASE = 'performsEvaluation(?u,?e), hasEvaluated(?e,?m), hasNotRated(?u,?c), '
RULES = {
 'R1': (BASE+'hasRating(?e,5.0), hasYear(?m,?y), hasYear(?c,?y)', 'Same release year as a five-star movie'),
 'R2': (BASE+'hasRating(?e,5.0), hasGenres(?m,?g), hasGenres(?c,?g)', 'Shares a genre with a five-star movie'),
 'R3': (BASE+'hasRating(?e,?r), greaterThan(?r,3.0), hasGenres(?m,?g), hasGenres(?c,?g)', 'Shares a genre with a movie rated above 3.0'),
 'R4': (BASE+'hasRating(?e,?r), greaterThan(?r,3.0), hasYear(?m,?y), hasYear(?c,?y)', 'Same release year as a movie rated above 3.0'),
 'R5': (BASE+'hasRating(?e,5.0), hasYear(?m,?y), hasYear(?c,?z), greaterThanOrEqual(?y,?z)', 'Released no later than a five-star movie'),
 'R6': (BASE+'hasRating(?e,5.0), hasYear(?m,?y), hasYear(?c,?z), greaterThanOrEqual(?z,?y)', 'Released no earlier than a five-star movie')}

def build(world=None, iri=IRI, rules=RULES, separate=False):
    """separate=True gives each rule its own consequent (wasRecommended_R1 ...), which the equivalence check needs."""
    onto = (world or ow.World()).get_ontology(iri+'#')
    with onto:
        class User(ow.Thing): comment = ['A user of the system.']
        class Movie(ow.Thing): comment = ['A movie of the catalog.']
        class Genre(ow.Thing): comment = ['A genre that a movie can have.']
        class Evaluation(ow.Thing): comment = ['A rating that one user gave to one movie.']
        class performsEvaluation(User >> Evaluation): comment = ['Links a user to an evaluation.']
        class hasEvaluated(Evaluation >> Movie): comment = ['Links an evaluation to the movie it rates.']
        class hasGenres(Movie >> Genre): comment = ['Links a movie to its genres.']
        class hasNotRated(User >> Movie): comment = ['Asserted for every movie without a known rating by the user. It does not state that the user has not watched the movie.']
        class wasRecommended(User >> Movie): comment = ['Never asserted; inferred by the rules.']
        class hasRating(ow.DataProperty): domain = [Evaluation]; range = [float]; comment = ['Score from 0.0 to 5.0.']
        class hasYear(ow.DataProperty): domain = [Movie]; range = [int]; comment = ['Release year.']
        for name,(body,text) in rules.items():
            head = 'wasRecommended'
            if separate:
                head += '_'+name; type(head,(wasRecommended,),{})
            rule = ow.Imp(); rule.set_as_rule(body+' -> '+head+'(?u,?c)'); rule.label = [name]; rule.comment = [text]
    return onto

if __name__ == '__main__':
    here = os.path.join(os.path.dirname(os.path.abspath(__file__)),'ontology'); os.makedirs(here,exist_ok=True)
    build().save(os.path.join(here,'movie-recommender.owl'),format='rdfxml'); print('written')
