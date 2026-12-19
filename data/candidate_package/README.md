# CompeteSignal Competitor Intelligence

## Overview

- You're an Analytics team member at a regional commercial insurer.
- Brokers upload competitor quote documents into DocIntel to speed up quoting with us.
- Documents come from Hong Kong, Malaysia, and Australia brokers — formats and quality vary widely.
- Not every quote we send turns into bound business for us.
- We've downloaded every document brokers uploaded into DocIntel so far.

**Data provided:**
- `business_package_quote_master_data.xlsx` — our own quotes and coverage lines.
- `competitor_docs/` — broker-uploaded documents under `hk/`, `my/`, and `au/`, by competitor.
- Full schema, formats, and languages covered in the Data pack section below.

## Your Task

**Objective: tell us how to improve our quote-to-bind rate using these documents.**

- Timing: 2 days max, ~1 day (8 hours) expected.
  - If well over, stop, note what's next, and submit what you have.
- Your solution must be genuinely powered by an LLM and/or ML model — not simply output from an
  AI coding assistant.

**Expected outputs** (two things only):
- Code repo, runnable, with its own README.
- Slide deck, max 8 slides, for a 20-min walkthrough — must cover:
  - Your insights, and the business action they support.
  - Technical solution design: why you picked certain models, what each was used for, and key
    design/architecture decisions.
  - AI-tool usage: which tools you used (Claude/ChatGPT/Copilot, etc.) and how, plus one example you
    corrected or rejected.
  - Cost: cost of the model(s)/API(s) your solution calls at runtime — model(s)/variant(s) used,
    rough token/call volume, total estimated cost.
    - Excludes any AI coding assistant used to help build the solution (e.g. Claude Code, Copilot,
      ChatGPT) — only your solution's own runtime cost counts.
    - Use your own LLM/API access for this (e.g. your own ChatGPT/Claude account or API key) — we
      don't issue credentials, a temp account, or reimburse usage; the cost is yours to cover.

**Next:** a ~30-minute conversation to walk through your approach and trade-offs.

## Data pack

### `business_package_quote_master_data.xlsx`
Our own quote, coverage, and risk-location data, one workbook with 6 sheets.

| sheet | grain | key columns |
|---|---|---|
| `Quotes` | one row per quote/policy submission | `quote_id`, `country`, `currency`, `insured_name`, `industry_label`, `hsic_code`, `piam_code`, `naics_code`, `sme_size_band` |
| `Coverages` | one row per product/coverage line within a quote (1–5 per quote, always includes Property/Fire) | `coverage_id`, `quote_id` (links to `Quotes`), `product_line`, `quoted_premium`, `coverage_limit`, `deductible`, `status` |
| `Risk_Locations` | one row per physical premises under a Property/Fire or Burglary coverage line | `risk_location_id`, `quote_id`, `coverage_id` (links to both), `address_city`, `occupancy_code`, `sum_insured_at_location`, `flood_indicator`, `earthquake_indicator`, `windstorm_indicator` |
| `HSIC_Mapping` | one row per HK industry code | `hsic_code` → `description` |
| `PIAM_Mapping` | one row per MY industry code | `piam_code` → `description` |
| `NAICS_Mapping` | one row per AU industry code | `naics_code` → `description` |

Three markets throughout: **HK** (Hong Kong), **MY** (Malaysia), **AU** (Australia). Each uses its
own industry classification scheme — HSIC (HK), PIAM (MY), **NAICS (AU)** — never more than one
populated per row.

**`Quotes` columns** (one row per quote/policy submission — quote-level only; no coverage-line
detail lives here):

| column | meaning | values |
|---|---|---|
| `quote_id` | unique quote reference | e.g. `QQ-HK-00001` — the HK/MY/AU segment after `QQ-` indicates country |
| `policy_number` | issued policy number | populated only for bound policies (at least one coverage line `Bound`), else blank |
| `quote_date` | date the quote was created | `YYYY-MM-DD` |
| `quote_valid_until` | quote expiry date | `YYYY-MM-DD` |
| `renewal_flag` | new business or renewal | `New Business`, `Renewal` |
| `previous_policy_number` | prior-term policy number | populated only if `renewal_flag` = `Renewal` |
| `period_of_insurance_from` / `period_of_insurance_to` | policy period | `YYYY-MM-DD`, 12 months apart |
| `country` | market the quote was issued in | `HK`, `MY`, `AU` |
| `currency` | policy currency | `HKD` (HK), `MYR` (MY), `AUD` (AU) |
| `channel` | how the customer got the quote | `Web Self-Serve`, `Mobile App`, `Broker-Assisted` |
| `insured_name` | name of the business being insured | free text |
| `insured_address_city` / `insured_address_state_province` | insured's address | city + region/state |
| `insured_registration_no` | business registration number | fictional `BR-` (HK) / `SSM-` (MY) / `ABN-` (AU) style |
| `industry_label` | industry of the client being insured | e.g. `Retail Trade`, `Construction` |
| `hsic_code` | Hong Kong industry code | populated for `HK` rows only, blank otherwise |
| `piam_code` | Malaysia industry code | populated for `MY` rows only, blank otherwise |
| `naics_code` | Australia industry code | populated for `AU` rows only, blank otherwise |
| `sme_size_band` | size of the client business | `Micro`, `Small`, `Medium` — relative sizing only |
| `broker_name` / `broker_code` | intermediary who placed the quote | `Direct` if `channel` ≠ `Broker-Assisted` |
| `underwriter_name` / `underwriting_team` | internal staff assigned | — |
| `branch_office` / `sales_region` | internal office grouping | — |
| `lead_source` | how the lead originated | e.g. `Web Search`, `Broker Network`, `Referral` |
| `payment_term` / `instalment_count` | payment structure | `Annual` or `Instalment` (2–12) |
| `tax_name` / `tax_applicable` / `tax_rate_pct` | local tax on the policy | `SST` (MY), `GST` (AU), none for `HK` |
| `discount_scheme` | discount applied at policy level | `None` or a named scheme |
| `client_tenure_years` | years as a client | `0` if `renewal_flag` = `New Business` |
| `number_of_coverages` | how many `Coverages` rows link to this quote | `1`–`5` |
| `total_sum_insured` / `total_premium` | aggregate across this quote's coverage lines | numeric |
| `quote_status_overall` | aggregate funnel status across coverage lines | `Quoted`, `Submitted`, `Partially Bound`, `Fully Bound`, `Lapsed` |
| `assigned_sales_rep` | internal sales rep | — |

**`Coverages` columns** (one row per product/coverage line within a quote, 1–5 per quote, always
including Property/Fire — coverage-level only; `quote_id` is its *only* link back to policy-level
data in `Quotes`):

| column | meaning | values |
|---|---|---|
| `coverage_id` | unique coverage-line reference | — |
| `quote_id` | links back to `Quotes` | the only policy-level cross-reference on this sheet |
| `section_number` | position within the policy's schedule of cover | `Section 1`, `Section 2`, ... |
| `product_line` | insurance product quoted | `Property / Fire`, `Workmen's Compensation`, `Public Liability`, `Business Interruption`, `Burglary` |
| `coverage_description` | what this section covers | free text |
| `sum_insured_basis` | basis for the sum insured | e.g. `Replacement Value`, `Limit of Indemnity` |
| `quoted_premium` | **our own** gross annual premium for this coverage line | numeric, policy currency |
| `net_premium` / `tax_amount` | premium breakdown | `quoted_premium` minus/plus tax |
| `commission_pct` / `commission_amount` | broker commission on this line | `0` if not broker-placed |
| `rate_percent` | premium rate on sum insured | numeric % |
| `loading_pct` / `discount_pct` | underwriting adjustments | numeric %, usually `0` |
| `coverage_limit` | liability/coverage limit on this line | numeric |
| `deductible` | deductible on this line | numeric |
| `excess_type` | how the excess applies | e.g. `Each and Every Loss`, `Per Event` |
| `indemnity_period_months` | only relevant for Business Interruption | blank for other products |
| `coverage_start_date` / `coverage_end_date` | this line's cover period | `YYYY-MM-DD` |
| `endorsement_code` / `endorsement_description` | any special terms attached | blank if none |
| `number_of_employees_covered` | only relevant for Workmen's Compensation | blank for other products |
| `claims_count_prior_3yrs` / `loss_ratio_pct_prior` | prior claims experience on this line | — |
| `status` | where this coverage line ended up in the funnel | `Quoted` → `Submitted` → `Bound` ; `Lapsed` |
| `days_in_funnel` | days elapsed from `quote_date` to reaching `status` | integer, days |

**`Risk_Locations` columns** — the most granular sheet (policy-location-coverage grain). Only
`Property / Fire` and `Burglary` coverage lines have risk locations (they're tied to named
premises; Public Liability/Workmen's Compensation/Business Interruption aren't):

| column | meaning | values |
|---|---|---|
| `risk_location_id` | unique location reference | — |
| `quote_id` | links back to `Quotes` (policy-level) | — |
| `coverage_id` | links back to `Coverages` (coverage-level) | — |
| `section_number` | matches the parent coverage's `section_number` | denormalized for convenience |
| `location_number` | position within this coverage's locations | `1`–`3` |
| `address_line1` / `address_city` / `address_state_province` / `country` | the premises' address | fictional |
| `year_of_construction` | — | `1960`–`2024` |
| `construction_type` | building construction class | e.g. `Class 1 - Reinforced Concrete` |
| `external_wall_material` / `roof_material` | building fabric | e.g. `Brick/Masonry`, `Concrete Slab` |
| `number_of_floors` / `floor_area_sqm` | building size | numeric |
| `number_of_buildings` | buildings on this location | `1`–`3`, almost always `1` |
| `high_rise_building` | derived from `number_of_floors` | `Yes` if `>= 15` floors, else `No` |
| `occupancy_description` / `occupancy_code` | nature of the premises | e.g. `Office premises` / `OCC-01` |
| `distance_to_coast_km` | — | numeric, km |
| `is_floating_location` | sum insured floats across a group of locations rather than being fixed here | `Yes`/`No`, rare |
| `risk_engineering_survey_conducted` | whether a site survey was done | `Yes`/`No` |
| `sum_insured_at_location` | this location's share of the coverage's `coverage_limit` | numeric, sums to `coverage_limit` across a coverage's locations |
| `flood_indicator` / `flood_sum_insured` | flood peril extension at this location | `Yes`/`No`; sum insured, `0` if `No` |
| `earthquake_indicator` / `earthquake_sum_insured` | earthquake peril extension at this location | `Yes`/`No`; sum insured, `0` if `No` |
| `windstorm_indicator` / `windstorm_sum_insured` | windstorm peril extension at this location | `Yes`/`No`; sum insured, `0` if `No` |

**Funnel logic:** every coverage line starts at `Quoted`. From there it either progresses toward
`Bound` (via `Submitted`) or exits as `Lapsed`. `status` is a snapshot of the furthest stage reached,
not a full history — if you need stage-by-stage conversion rates, treat `Quoted`→`Submitted`→`Bound`
as an implied order and `Lapsed` as an exit at an unspecified point in that order. Each quote can carry
1–5 coverage lines (always including Property/Fire), each with its own `status`.

### `competitor_docs/`
Competitor quotation documents, uploaded by brokers into DocIntel, under `hk/`, `my/`, and `au/` —
three markets: Hong Kong, Malaysia, Australia.

**Folder structure:**
```
competitor_docs/
  hk/
    <competitor_slug>/   one folder per top competitor by HK document count
    all_others/          every other HK competitor, lumped together
    broker_roundups/     multi-competitor comparison sheets (see below)
  my/
    <competitor_slug>/ , all_others/ , broker_roundups/   (same idea, Malaysia)
  au/
    <competitor_slug>/ , all_others/ , broker_roundups/   (same idea, Australia)
```
Within a competitor's folder, files are named after the insured and document type (e.g.
`golden_meal_sdn_bhd_renewal_notice.docx`, `pacific_engineering_policy_schedule_2026.pdf`) — not a
bare sequence number. You'll need to walk the folder tree recursively; don't hardcode competitor
folder names, as `all_others` can contain more than one underlying competitor.

**File formats are mixed on purpose:**
- Mostly multi-page renewal notices / policy schedules (`.docx`/`.pdf`, 1–5 sections each, always
  including Property/Fire).
- Rest: single-page `.pdf`/`.jpg`/`.png`/`.docx`/`.xlsx`/`.txt`.
- Malaysia docs often bilingual Malay/English; some HK docs are Traditional Chinese scans or
  handwritten-cursive; Australia docs are pure English.
- Don't assume one parsing method, language, or document type fits every file.

**Renewal notices / policy schedules:**
- One insurer, one client, full package (1–5 sections, always including Property/Fire) — policy
  info → insured details → schedule-of-cover table → premium summary.
- Renewal notices also reference a previous policy number and a renewal due date.

**`broker_roundups/`:**
- One client's quotes from several different insurers for one coverage need — same insured
  company and product, different competitor per row.

- Roundups always carry multiple separate quotes per file; renewal notices/schedules can too
  (1–5 sections) — every other format is one quote per file.
- Every document should contain, in some form: insurer, product, country, premium, limit,
  deductible, effective date, insured name, and some indication of industry.
- Field names/layout/language won't always match or be consistent between files — normalising
  this is part of the task.

**A few things to note about these documents:**
- `insured_name` also appears in the master data, but spelling may not match exactly.
- HK and AU docs describe the business only in free text (no code shown).
- MY docs sometimes state the PIAM code, sometimes only free text —
  `HSIC_Mapping`/`PIAM_Mapping`/`NAICS_Mapping` are your reference either way.
