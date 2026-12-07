import pandas as pd
import pytest

from lapse.data.events import EVENT_TYPES, generate_events
from lapse.data.generate import DAYS_PER_MONTH, OBSERVATION_END, generate_policies


@pytest.fixture(scope="module")
def policies() -> pd.DataFrame:
    return generate_policies(n_policies=20_000, seed=7)


@pytest.fixture(scope="module")
def events(policies) -> pd.DataFrame:
    return generate_events(policies, seed=11)


def test_has_expected_columns(events):
    assert list(events.columns) == ["policy_id", "event_date", "event_type"]


def test_all_event_types_occur_and_no_others(events):
    assert set(events["event_type"]) == set(EVENT_TYPES)


def test_events_belong_to_known_policies(policies, events):
    assert set(events["policy_id"]) <= set(policies["policy_id"])


def test_events_fall_while_policy_in_force(policies, events):
    merged = events.merge(policies[["policy_id", "start_date", "lapse_date"]], on="policy_id")
    in_force_until = merged["lapse_date"].fillna(OBSERVATION_END)
    assert (merged["event_date"] >= merged["start_date"]).all()
    assert (merged["event_date"] <= in_force_until).all()


def test_same_seed_gives_identical_events(policies):
    sample = policies.head(500)
    pd.testing.assert_frame_equal(generate_events(sample, seed=3), generate_events(sample, seed=3))


def test_indexation_only_for_indexed_policies_after_first_year(policies, events):
    indexation = events[events["event_type"] == "indexation"].merge(policies, on="policy_id")
    assert indexation["_indexed"].all()
    assert ((indexation["event_date"] - indexation["start_date"]).dt.days >= 365).all()


def test_missed_payments_more_frequent_for_policies_that_lapse(policies, events):
    in_force_until = policies["lapse_date"].fillna(OBSERVATION_END)
    months_in_force = (in_force_until - policies["start_date"]).dt.days / DAYS_PER_MONTH
    missed_counts = events.loc[events["event_type"] == "missed_payment", "policy_id"].value_counts()
    missed = policies["policy_id"].map(missed_counts).fillna(0)

    lapsed = policies["lapse_date"].notna()
    lapsed_rate = missed[lapsed].sum() / months_in_force[lapsed].sum()
    in_force_rate = missed[~lapsed].sum() / months_in_force[~lapsed].sum()
    assert lapsed_rate > 1.3 * in_force_rate
