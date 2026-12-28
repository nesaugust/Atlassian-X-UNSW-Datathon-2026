from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

from pipeline import (
    CATEGORICAL_FEATURES,
    NUMERIC_FEATURES,
    build_ticket_table,
    build_usage_features,
    load_data,
    validate_sources,
)

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def sources():
    return load_data(ROOT / "data")


@pytest.fixture(scope="module")
def joined(sources):
    tickets, customers, usage = sources
    return build_ticket_table(tickets, customers, build_usage_features(usage))


def test_sources_are_valid_and_every_key_matches(sources):
    quality = validate_sources(*sources)
    assert quality["ticket_email_match_rate"] == 1
    assert quality["usage_customer_match_rate"] == 1


def test_validation_rejects_duplicate_customers(sources):
    tickets, customers, usage = sources
    customers = customers.copy()
    customers.loc[1, "Customer ID"] = customers.loc[0, "Customer ID"]
    with pytest.raises(ValueError, match="unique"):
        validate_sources(tickets, customers, usage)


def test_joins_do_not_add_or_lose_tickets(sources, joined):
    table, quality = joined
    assert len(table) == len(sources[0])
    assert quality["missing_customer_id_after_join"] == 0


def test_outcome_fields_are_not_model_inputs():
    leaky = {"Ticket Type", "Ticket Subject", "Customer Satisfaction Rating", "Resolution Hours Clean"}
    assert not leaky & set(CATEGORICAL_FEATURES + NUMERIC_FEATURES)


def test_dashboard_runs():
    assert not AppTest.from_file(str(ROOT / "app.py"), default_timeout=90).run().exception
