"""Pruebas de las funciones puras de la evaluación (eval/metrics.py). No usan red."""

import math

import random

import pytest
from sklearn.metrics import f1_score

from eval.metrics import (
    NO_CATEGORY,
    NO_MATCH,
    amounts_match,
    bootstrap_interval,
    corpus_wer,
    macro_f1,
    normalize_for_wer,
    number_to_words,
    pair_categories,
    percentile,
    wilson_interval,
)


@pytest.mark.parametrize("n, words", [
    (0, "cero"),
    (21, "veintiuno"),
    (45, "cuarenta y cinco"),
    (100, "cien"),
    (101, "ciento uno"),
    (1000, "mil"),
    (1500, "mil quinientos"),
    (2600, "dos mil seiscientos"),
    (21000, "veintiún mil"),
    (31000, "treinta y un mil"),
    (201000, "doscientos un mil"),
    (650000, "seiscientos cincuenta mil"),
    (1_000_000, "un millón"),
    (2_500_000, "dos millones quinientos mil"),
])
def test_number_to_words(n: int, words: str) -> None:
    assert number_to_words(n) == words


@pytest.mark.parametrize("whisper, literal", [
    ("Pagué $2.600 del pasaje.", "pagué dos mil seiscientos del pasaje"),
    ("Pagué 2600 del pasaje", "Pagué dos mil seiscientos del pasaje."),
    ("Recarga de 20 lucas", "Recarga de veinte lucas."),
    ("Pagué 1.000.000 del arriendo", "Pagué un millón del arriendo"),
    ("¿Cuánto llevo?", "cuanto llevo"),
    ("Compré 21.000 de arroz", "compré veintiún mil de arroz"),
])
def test_normalize_writes_numbers_one_way(whisper: str, literal: str) -> None:
    assert normalize_for_wer(whisper) == normalize_for_wer(literal)


def test_normalize_keeps_enye() -> None:
    assert normalize_for_wer("Plátano, yuca y ÑAME.") == "platano yuca y ñame"


def test_corpus_wer_counts_errors_over_reference_words() -> None:
    # 1 palabra cambiada de 4 en la primera frase, 0 en la segunda -> 1/8
    refs = ["pagué el gas hoy", "una recarga de mil"]
    hyps = ["pagué el bus hoy", "una recarga de 1000"]
    assert corpus_wer(refs, hyps) == pytest.approx(1 / 8)


def test_corpus_wer_with_empty_hypothesis_counts_all_deletions() -> None:
    assert corpus_wer(["cuéntame un chiste"], [""]) == pytest.approx(1.0)


def test_amounts_match_ignores_order_but_not_count() -> None:
    assert amounts_match([2600, 2000], [2000, 2600])
    assert not amounts_match([2600, 2000], [4600])
    assert not amounts_match([2000], [2000, 2000])
    assert not amounts_match([6000], [None])


def test_pair_categories_matches_by_amount() -> None:
    expected = [(2600, "Transporte"), (2000, "Comida y antojos"), (5000, "Recargas y datos")]
    predicted = [(2000, "Comida y antojos"), (2600, None)]
    assert pair_categories(expected, predicted) == [
        ("Transporte", NO_CATEGORY),
        ("Comida y antojos", "Comida y antojos"),
        ("Recargas y datos", NO_MATCH),
    ]


def test_pair_categories_uses_each_predicted_expense_once() -> None:
    expected = [(1000, "Comida y antojos"), (1000, "Transporte")]
    predicted = [(1000, "Comida y antojos")]
    assert pair_categories(expected, predicted)[1] == ("Transporte", NO_MATCH)


def test_macro_f1_perfect_and_unmatched() -> None:
    assert macro_f1([("Ocio", "Ocio"), ("Salud", "Salud")]) == pytest.approx(1.0)
    # Salud nunca acierta -> su F1 es 0; Ocio es 1 -> promedio 0,5
    assert macro_f1([("Ocio", "Ocio"), ("Salud", NO_MATCH)]) == pytest.approx(0.5)
    assert math.isnan(macro_f1([]))


def test_macro_f1_equals_sklearn() -> None:
    rng = random.Random(7)
    labels = ["Ocio", "Salud", "Mercado", "Otros"]
    pairs = [(rng.choice(labels), rng.choice([*labels, NO_MATCH, NO_CATEGORY])) for _ in range(200)]
    expected = f1_score([t for t, _ in pairs], [p for _, p in pairs], labels=sorted({t for t, _ in pairs}),
                        average="macro", zero_division=0)
    assert macro_f1(pairs) == pytest.approx(expected)


def test_wilson_interval_contains_proportion_and_stays_in_range() -> None:
    low, high = wilson_interval(34, 40)
    assert low < 34 / 40 < high
    assert wilson_interval(40, 40)[1] == pytest.approx(1.0)
    assert wilson_interval(0, 10)[0] == pytest.approx(0.0)
    assert all(math.isnan(x) for x in wilson_interval(0, 0))


def test_bootstrap_interval_is_reproducible_and_brackets_mean() -> None:
    values = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0]
    mean = lambda xs: sum(xs) / len(xs)  # noqa: E731
    first = bootstrap_interval(values, mean, n_resamples=500, seed=1)
    assert first == bootstrap_interval(values, mean, n_resamples=500, seed=1)
    assert first[0] < 4.5 < first[1]


def test_percentile_matches_linear_interpolation() -> None:
    assert percentile([1, 2, 3, 4], 50) == pytest.approx(2.5)
    assert percentile([5, 1, 3], 95) == pytest.approx(4.8)
