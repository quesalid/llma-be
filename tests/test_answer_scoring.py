import pytest

from lib.runners.answer_scoring import (
    answer_score,
    critical_tokens,
    expected_calibration_error,
    is_correct,
    win_rate,
)

DIRECTS = "Chi dirige il reparto IT?"
CALLS = "Devo telefonare al reparto IT: che numero compongo?"


def test_same_fact_in_different_words_is_correct():
    assert is_correct("L'interno del reparto IT è 107.", "Componi l'interno 107.", CALLS)
    assert is_correct("Il responsabile del reparto IT è Elena Ricci", "Il reparto IT è diretto da Elena Ricci.", DIRECTS)


def test_wrong_fact_in_the_same_sentence_is_not_correct():
    # Stessa struttura, dato sbagliato: le parole comuni non devono bastare.
    assert not is_correct("Il reparto IT è diretto da Luca Conti.", "Il reparto IT è diretto da Elena Ricci.", DIRECTS)
    assert not is_correct("Componi l'interno 104.", "Componi l'interno 107.", CALLS)
    # Metà del dato (solo il nome) non basta.
    assert not is_correct("Il reparto è diretto da Elena.", "Il reparto IT è diretto da Elena Ricci.", DIRECTS)


def test_critical_tokens_are_numbers_and_proper_names():
    assert critical_tokens("Il reparto IT è diretto da Elena Ricci.") == {"it", "elena", "ricci"}
    assert critical_tokens("Componi l'interno 107.") == {"107"}
    # La maiuscola a inizio frase non fa di una parola un nome proprio.
    assert critical_tokens("Certo. Ferie con dieci giorni di anticipo.") == set()


def test_without_critical_data_most_informative_words_are_enough():
    reference = "Le ferie si chiedono con dieci giorni di anticipo."
    assert is_correct("Si chiedono dieci giorni prima, con anticipo.", reference, "Come chiedo le ferie?")
    assert not is_correct("Basta una mail.", reference, "Come chiedo le ferie?")


def test_score_is_graded_for_the_win_rate():
    reference = "Il reparto IT è diretto da Elena Ricci."
    assert answer_score("Elena Ricci", reference, DIRECTS) == 1.0
    assert answer_score("Elena Bianchi", reference, DIRECTS) == pytest.approx(0.5)
    assert answer_score("Non lo so", reference, DIRECTS) == 0.0


def test_win_rate_counts_ties_as_half():
    assert win_rate([1.0, 0.5, 0.0, 0.3], [0.0, 0.5, 1.0, 0.1]) == pytest.approx(2.5 / 4)


def test_calibration_error():
    # Sempre sicuro e sempre giusto: calibrazione perfetta.
    assert expected_calibration_error([1.0, 1.0], [True, True]) == pytest.approx(0.0)
    # Sicuro al 90% ma sempre sbagliato: errore 0.9.
    assert expected_calibration_error([0.9, 0.9, 0.9], [False, False, False]) == pytest.approx(0.9)
    # Metà sicuro e metà giusto: calibrato.
    assert expected_calibration_error([0.5, 0.5], [True, False]) == pytest.approx(0.0)
