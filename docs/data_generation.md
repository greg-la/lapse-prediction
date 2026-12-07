# Synthetic data generation

All data in this project is synthetic. Every distribution, rate and relationship is an invented, round-number assumption chosen for a portfolio demonstration. None is calibrated to any real insurer's data, and model metrics on this data are not evidence of real-world performance.

## Entry points

| Function | Module | Output |
|---|---|---|
| `generate_policies(n_policies, seed)` | `lapse.data.generate` | One row per policy, including the lapse outcome |
| `generate_events(policies, seed)` | `lapse.data.events` | One row per event (`policy_id`, `event_date`, `event_type`) |
| `drop_internal_columns(df)` | `lapse.data.generate` | Removes simulation-only columns (prefixed `_`) |

Both generators use a local random generator, so the same inputs and seed always give identical output.

```powershell
uv run python -c "from lapse.data.generate import generate_policies; from lapse.data.events import generate_events; p = generate_policies(20000, seed=7); e = generate_events(p, seed=11); print(p.shape, e.shape)"
```

All parameter values below are named constants at the top of `generate.py` and `events.py` (for example `BASE_ANNUAL_LAPSE_BY_YEAR`, `PRE_LAPSE_MISSED_PAYMENT`). This document mirrors them; if the two disagree, the code is authoritative and this document needs updating.

## Observation window

The data represents an extract taken on **31 Dec 2025** (`OBSERVATION_END`). New business is written continuously from 1 Jan 2018 to 29 Dec 2025. Policies still in force at the extract date have no `lapse_date`: they are **censored**, meaning they have not lapsed *yet*. This is not the same as never lapsing.

## Policy table

| Column | Generation |
|---|---|
| `policy_id` | Sequential: `P000001`, `P000002`, … |
| `start_date` | Uniform over 2018-01-01 to 2025-12-29 |
| `age_at_start` | Uniform integer, 18–65 inclusive |
| `product_type` | Term life 50%, income protection 20%, mortgage protection 30% |
| `term_years` | 10, 15, 20, 25 or 30, equally likely |
| `sum_assured` | Lognormal, median 200,000, sigma 0.5; rounded to the nearest 1,000 |
| `annual_premium` | Priced (see below); 2 decimal places |
| `premium_frequency` | Monthly 80%, annual 20% |
| `payment_method` | Direct debit 85%, card 15% |
| `broker_code` | `B01`–`B20`, equally likely |
| `region` | Dublin 30%, rest of Leinster 25%, Munster 27%, Connacht/Ulster 18%. **No effect on anything** (control feature) |
| `_latent_pressure` | Internal. Lognormal, median 1.0, sigma 0.35. Hidden financial pressure |
| `_indexed` | Internal. True for 60% of policies: premium increases each anniversary |
| `lapse_date` | Simulated (see below); empty if censored |

### Premium pricing

```text
annual_premium = sum_assured / 1000 × 1.2 × exp(0.06 × (age_at_start − 40)) × product factor × noise
```

- Product factor: income protection 2.5, term life 1.0, mortgage protection 0.8
- Noise: lognormal, median 1.0, sigma 0.15

## Lapse simulation

Each policy is followed month by month from its start date through its last complete policy month before the extract date. Policies started in the final month before the extract have no months at risk. In each month it lapses with probability:

```text
monthly risk = baseline for the policy year × driver multipliers   (capped at 1)
```

**Baseline:** annual lapse rates of 12% in policy year 1, 9% in year 2 and 6% from year 3, converted to monthly rates.

| Driver | Multiplier |
|---|---|
| Premium frequency | Monthly 1.5; annual 1.0 |
| Payment method | Card 1.4; direct debit 1.0 |
| Product | Income protection 1.2; term life 1.0; mortgage protection 0.7 |
| Annual premium | 1.2 per doubling of premium; 1.0 at €250 |
| Broker | One random value per broker: lognormal, median 1.0, sigma 0.15 |
| Hidden pressure | `_latent_pressure` |
| Indexation | 2.0 in the month of each indexation and the month after (indexed policies, policy year 2 onwards) |
| Age, region | No direct effect (age acts only through premium) |

A lapse is dated at the end of the policy month in which it occurs.

## Events table

Events are drawn month by month while a policy is in force: up to and including the lapse month for lapsed policies, or through the last complete policy month before the extract date for censored ones. Each event type occurs at most once per policy per month, on a random day within that month.

| Event type | Monthly probability |
|---|---|
| `missed_payment` | 0.008 × pressure^1.5 × frequency factor (monthly 1.0, annual 0.3); **4x in the 3 months up to and including lapse** |
| `contact` | 0.015 × pressure^0.5; 2x in the indexation window; **3x in the 2 months up to and including lapse** |
| `amendment` | 0.004 × pressure |
| `indexation` | Certain on each policy anniversary for indexed policies, from the first anniversary onwards |

With 20,000 policies (seed 7) and events seed 11, the generator produces 44,718 events.

## Designed relationships and their purpose

- **Hidden pressure** drives both lapse and missed payments, contacts and amendments. Events therefore predict lapse, as in real portfolios, without the outcome being encoded directly.
- **The run-up to lapse** (missed payments and contacts rising before lapse) is the strongest signal in the data. Any feature computed using information after the snapshot date will leak it. Feature code must be tested against this.
- **Region** has no effect. If a model ranks it as important, this points to overfitting, leakage or a bug.
- **Internal columns** (`_latent_pressure`, `_indexed`) must never reach a model. `drop_internal_columns` removes them, and a test enforces this.

## Known limitations

- All parameters are invented; relative effects are plausible in direction, not calibrated in size.
- No term expiries: the earliest policy starts in 2018 and the shortest term is 10 years.
- Term is independent of age, so some policies would run past a realistic maximum age.
- Income protection cover is modelled as a lump sum.
- No reinstatement after lapse, and no seasonality.
- At most one event of each type per policy per month.
- Indexation applies on every anniversary for indexed policies; no individual opt-outs.
- Broker effects are present but not tested, as sampling noise per broker is comparable to the effect size.