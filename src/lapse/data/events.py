"""Generate a synthetic, dated event history for each policy.

Events are drawn month by month while a policy is in force: from its start date
to its lapse date, or to OBSERVATION_END if still in force. All rates are invented.
"""

import numpy as np
import pandas as pd

from lapse.data.generate import DAYS_PER_MONTH, OBSERVATION_END, indexation_window

EVENT_TYPES = ("missed_payment", "contact", "amendment", "indexation")

# Monthly event probabilities before multipliers (invented).
MISSED_PAYMENT_BASE_RATE = 0.008
MISSED_PAYMENT_PRESSURE_EXPONENT = 1.5
MISSED_PAYMENT_FREQUENCY_FACTOR = {"monthly": 1.0, "annual": 0.3}
CONTACT_BASE_RATE = 0.015
CONTACT_PRESSURE_EXPONENT = 0.5
CONTACT_INDEXATION_FACTOR = 2.0  # policyholders query price increases
AMENDMENT_BASE_RATE = 0.004
AMENDMENT_PRESSURE_EXPONENT = 1.0  # e.g. reducing cover under financial pressure

# Run-up to lapse: (months up to and including the lapse month, rate multiplier).
PRE_LAPSE_MISSED_PAYMENT = (3, 4.0)
PRE_LAPSE_CONTACT = (2, 3.0)


def generate_events(policies: pd.DataFrame, seed: int) -> pd.DataFrame:
    """Return one row per event: policy_id, event_date, event_type.

    `policies` must come from `generate_policies`, as the internal columns drive
    event rates. Same policies and seed -> same output.
    """
    rng = np.random.default_rng(seed)
    n = len(policies)

    start = policies["start_date"]
    lapsed = policies["lapse_date"].notna().to_numpy()
    in_force_until = policies["lapse_date"].fillna(OBSERVATION_END)
    months_span = (in_force_until - start).dt.days.to_numpy() / DAYS_PER_MONTH
    active_months = np.where(lapsed, np.ceil(months_span), np.floor(months_span)).astype(int)

    max_months = max(int(active_months.max()), 1)
    month_index = np.arange(max_months)
    active = month_index[None, :] < active_months[:, None]
    months_to_lapse = (active_months - 1)[:, None] - month_index[None, :]  # 0 = lapse month

    pressure = policies["_latent_pressure"].to_numpy()[:, None]
    indexed = policies["_indexed"].to_numpy()[:, None]
    frequency = policies["premium_frequency"].map(MISSED_PAYMENT_FREQUENCY_FACTOR)
    frequency_factor = frequency.to_numpy()[:, None]
    in_index_window = indexed & indexation_window(month_index)[None, :]
    anniversary = indexed & ((month_index >= 12) & (month_index % 12 == 0))[None, :]

    probabilities = {
        "missed_payment": (
            MISSED_PAYMENT_BASE_RATE
            * pressure**MISSED_PAYMENT_PRESSURE_EXPONENT
            * frequency_factor
            * _pre_lapse_factor(lapsed, months_to_lapse, PRE_LAPSE_MISSED_PAYMENT)
        ),
        "contact": (
            CONTACT_BASE_RATE
            * pressure**CONTACT_PRESSURE_EXPONENT
            * np.where(in_index_window, CONTACT_INDEXATION_FACTOR, 1.0)
            * _pre_lapse_factor(lapsed, months_to_lapse, PRE_LAPSE_CONTACT)
        ),
        "amendment": AMENDMENT_BASE_RATE * pressure**AMENDMENT_PRESSURE_EXPONENT,
        "indexation": anniversary.astype(float),  # certain on each anniversary
    }

    frames = []
    for event_type in EVENT_TYPES:
        probability = np.minimum(probabilities[event_type], 1.0)
        occurs = (rng.random((n, max_months)) < probability) & active
        rows, months = np.nonzero(occurs)
        within_month = 0.0 if event_type == "indexation" else rng.random(len(rows))
        offset_days = np.floor((months + within_month) * DAYS_PER_MONTH)
        frames.append(
            pd.DataFrame(
                {
                    "policy_id": policies["policy_id"].iloc[rows].to_numpy(),
                    "event_date": start.iloc[rows].reset_index(drop=True)
                    + pd.to_timedelta(pd.Series(offset_days), unit="D"),
                    "event_type": event_type,
                }
            )
        )

    events = pd.concat(frames, ignore_index=True)
    return events.sort_values(["policy_id", "event_date", "event_type"]).reset_index(drop=True)


def _pre_lapse_factor(
    lapsed: np.ndarray, months_to_lapse: np.ndarray, window: tuple[int, float]
) -> np.ndarray:
    """Rate multiplier for the months leading up to (and including) a lapse."""
    months, factor = window
    return np.where(lapsed[:, None] & (months_to_lapse < months), factor, 1.0)
