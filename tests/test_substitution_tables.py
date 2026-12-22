import pytest

from img_enc.data import SUBSTITUTIONS as TABLES


def test_there_are_30_tables():
    assert len(TABLES) == 30


@pytest.mark.parametrize("name", TABLES)
def test_table_uses_every_value_exactly_once(name):
    assert sorted(TABLES[name]) == list(range(256))


@pytest.mark.parametrize("name", TABLES)
def test_table_is_not_just_a_shift(name):
    table = TABLES[name]
    differences = {(table[i] - i) % 256 for i in range(256)}
    assert len(differences) > 1


def test_tables_are_all_different():
    as_tuples = [tuple(t) for t in TABLES.values()]
    assert len(set(as_tuples)) == len(as_tuples)
