import json

import pytest

from mcp_server.tools.business_database import (
    initialize_database,
    list_clients,
    search_clients,
)


@pytest.fixture
def database_path(tmp_path):
    path = tmp_path / "business.sqlite"
    initialize_database(path)
    return path


def test_initialize_database_is_repeatable(database_path):
    initialize_database(database_path)

    clients = json.loads(list_clients(database_path=database_path))

    assert len(clients) == 4
    assert clients[0]["name"] == "Entreprise Exemple Alpha"


def test_list_clients_respects_limit(database_path):
    clients = json.loads(list_clients(limit=2, database_path=database_path))

    assert len(clients) == 2


def test_search_clients_matches_name_without_case_sensitivity(database_path):
    clients = json.loads(
        search_clients("alpha", database_path=database_path)
    )

    assert len(clients) == 1
    assert clients[0]["name"] == "Entreprise Exemple Alpha"


def test_search_clients_matches_sector_or_city(database_path):
    sector_results = json.loads(
        search_clients("agriculture", database_path=database_path)
    )
    city_results = json.loads(
        search_clients("Toamasina", database_path=database_path)
    )

    assert sector_results[0]["name"] == "Entreprise Exemple Delta"
    assert city_results[0]["name"] == "Entreprise Exemple Bêta"


def test_search_clients_treats_sql_as_search_text(database_path):
    clients = json.loads(
        search_clients("' OR 1=1 --", database_path=database_path)
    )

    assert clients == []


@pytest.mark.parametrize("limit", [0, -1, 51])
def test_list_clients_rejects_out_of_range_limit(database_path, limit):
    with pytest.raises(ValueError):
        list_clients(limit=limit, database_path=database_path)


def test_list_clients_rejects_boolean_limit(database_path):
    with pytest.raises(TypeError):
        list_clients(limit=True, database_path=database_path)


@pytest.mark.parametrize("query", ["", "   "])
def test_search_clients_rejects_empty_query(database_path, query):
    with pytest.raises(ValueError):
        search_clients(query, database_path=database_path)
