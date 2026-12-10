# Data quality

Rules are declared in [`config/quality_rules.yaml`](../config/quality_rules.yaml), grouped by
dataset. They run after transformation (so they see canonical column names and types) and
before anything is published or embedded.

## Rule types

| type | level | parameters | fails when |
|---|---|---|---|
| `not_null` | row | `column` | value is null (including values that could not be type-coerced) |
| `unique` | row | `columns`, optional `keep_first` | the key is repeated. By default **every** row in a conflicting group is flagged, because there is no way to know which one is right. `keep_first: true` flags only the later copies |
| `range` | row | `column`, `min` and/or `max` (inclusive) | value is outside the bounds |
| `regex` | row | `column`, `pattern` (full match) | a non-null value does not match |
| `accepted_values` | row | `column`, `values` | a non-null value is not in the list |
| `referential` | row | `column`, `ref_dataset`, `ref_column` | value (or null) is missing from the **clean** rows of the reference dataset |
| `freshness` | dataset | `column`, `max_age_days` | newest timestamp is older than `max_age_days` relative to `as_of` (default: today) |
| `row_count` | dataset | `min` and/or `max` | dataset size is out of bounds |

Rule definitions are checked when they load. For example, a `regex` rule without a `pattern`
is a configuration error, so it can never silently pass.

## Severity and the quality gate

| severity | row-level failure | run outcome |
|---|---|---|
| `warning` | reported, row kept | unaffected |
| `error` | row moved to quarantine | unaffected |
| `critical` | row moved to quarantine | run fails if `failure_rate > max_failure_rate` (default `0.0`) |

`max_failure_rate` turns a rule into a tolerance budget. In the sample config,
`prices.close_present` is critical with a 2% budget: a handful of missing closes are
quarantined and the run continues, but if a feed arrives with 10% nulls the whole run stops.

When a critical rule is breached, the run is recorded as `failed_quality`. The reports and
quarantine files are still written, but **nothing is published**: no curated parquet and no
new vectors. The previous good index keeps serving. `pipeline run` and `pipeline validate`
exit with code 1, so a scheduler or CI job sees the failure.

## Quarantine

Each quarantined row keeps all its columns plus `_failed_rules`, a `;`-separated list of every
rule it failed (one row can fail several rules). Quarantine files are written per run to
`artifacts/runs/<run_id>/quarantine/<dataset>.parquet`, so they can be inspected, fixed at the
source and replayed.

Before the rules run, two things are handled in the transform step and recorded in lineage
rather than quarantined:

- **exact duplicate rows** are dropped (`exact_duplicates_dropped`);
- **type-coercion failures** (for example `"TBC"` in a numeric column) become null and are
  counted per column (`coercion_failures`). A `not_null` rule then decides how serious that is.

## Injected defects in the synthetic data

`pipeline seed` adds these defects on purpose so that every rule type has something to catch.
They are test fixtures, not mistakes:

| dataset | defect | caught by |
|---|---|---|
| companies | exact duplicate row | transform de-dup |
| companies | `VXLY` with LEI `BADLEI123` | `lei_format` (error) |
| companies | ticker `" aurc "` | normalised by transform (upper/strip) |
| prices | 12 exact duplicate rows | transform de-dup |
| prices | 6 null closes | `close_present` (critical, 2% budget, passes) |
| prices | 3 negative closes | `close_positive` |
| prices | 5 rows for unknown ticker `ZZZZ` | `resolved_to_master` |
| prices | same ticker/date with two different closes | `one_price_per_day` (both rows) |
| fundamentals | names spelled differently, incl. a typo | entity resolution (`name_exact`, `name_fuzzy`) |
| fundamentals | `Unknown Widgets LLC` | `resolved_to_master` |
| fundamentals | negative revenue | `revenue_non_negative` |
| fundamentals | EPS `n/a` and `TBC` | `eps_present` (warning) |
| documents | `VXLY_press_release_*.md` (company not in clean master) | `resolved_to_master` |
| documents | `LARC_press_release_*.md` stub with 1 word | `has_content` |
| documents | `HLXB_earnings_call_copy.md`, a byte-identical copy of another filing | `no_duplicate_text` (`keep_first`) |
| documents | HTML tags, entities, typographic quotes, page numbers, boilerplate | text cleaning |

## Sample report (excerpt)

```markdown
## prices

rows in: 3042 | exact duplicates dropped: 12 | quarantined: 16 | rows out: 3014

| rule | type | column | severity | failed / total | result |
|---|---|---|---|---|---|
| resolved_to_master | referential | company_id | error | 5 / 3030 | FAIL |
| close_present | not_null | close | critical | 6 / 3030 | PASS |
| close_positive | range | close | error | 3 / 3030 | FAIL |
| volume_non_negative | range | volume | error | 0 / 3030 | PASS |
| one_price_per_day | unique | company_id,date | error | 2 / 3030 | FAIL |
| prices_fresh | freshness | date | critical | latest 2026-12-10 is 0 day(s) old (max 7) | PASS |
```

`close_present` shows **PASS** even though 6 rows failed: they are within the 2% budget and
were quarantined. Warning-level failures show as **WARN**.

## Adding a rule

```yaml
datasets:
  prices:
    - name: high_non_negative
      type: range
      column: high
      min: 0
      severity: warning
```

No code change is needed for the existing rule types. A new rule type means one branch in
`aidp.quality._failing_mask` (row-level) or `_dataset_check` (dataset-level), plus a test.
