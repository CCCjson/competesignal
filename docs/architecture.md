# CompeteSignal: architecture and design

This document defines what the system does and the contracts between its parts.

## 1. Purpose

Brokers upload competitor quote documents. Our own quotes do not always bind. The system turns the uploaded documents into a structured table of competitor offers, builds a market reference price from them, and measures how our price position relates to binding, so that the business can act on quote-to-bind rate.

The system has two kinds of model at runtime:

- **Language models** from three vendors read documents and check each other.
- **Statistical models** estimate a market reference price and the probability that a quoted coverage line binds.

Nothing in the pipeline requires a person to label, enter or adjudicate a value.

## 2. Inputs

All inputs live under `data/candidate_package/`.

| Input | Content |
|---|---|
| `business_package_quote_master_data.xlsx` | Our quotes. Sheets `Quotes` (15,496 rows), `Coverages` (34,010), `Risk_Locations` (25,318) and three industry mapping sheets. |
| `competitor_docs/` | 200 files under `hk/`, `my/`, `au/`. |

### 2.1 Document inventory

These counts are assertions the pipeline checks at start-up.

| Group | Files | Offers | Route |
|---|---:|---:|---|
| Multi-page template (renewal notice or policy schedule): 84 PDF, 70 DOCX | 154 | 350 | text |
| Single-page quote with text: 6 DOCX, 6 XLSX, 5 TXT | 17 | 17 | text |
| Single-page image quote: 13 JPG or PNG, 11 image-only PDF | 24 | 24 | vision |
| Broker comparison sheet: image-only PDF | 5 | 19 | vision |
| **Total** | **200** | **410** | 171 text, 29 vision |

Facts about the documents that the design depends on:

- Two files share the file name `ironbark_textiles_holdings_sdn_bhd_policy_schedule_2026.docx` in different folders. File name is never an identifier.
- `all_others/` folders contain several insurers. Folder name is never used to identify an insurer.
- Template section premiums sum to `Total Base Premium` in every template. Tax (GST 10% in AU, SST 6% in MY, none in HK) and a document processing fee are added afterwards to give `Total Premium Due`.
- The `Net Rate` printed in templates does not equal premium divided by limit. Rates in documents are ignored.
- Every template ends with a Debit Note and Payment Remittance. Renewal notices print a Renewal Due Date about a year after the period start. Some sections contain an item breakdown, clause sub-limits or an employee earnings table. None of these is an offer.
- Dates appear as `2026-10-26`, `17/07/2026` (day/month/year) and `30 Jun 2026`.
- Six Malaysian single-page offers print `MYR` but no country.
- At least two Hong Kong images are Traditional Chinese forms whose insurer name appears only in Chinese.
- One DOCX contains the words "scanned copy" in readable text. Routing never depends on words inside a document.
- Broker comparison sheets are wide strips (up to about 1980 × 238 pixels) with a `Quote Ref` column. The same insurer can appear in two rows.
- Insured names differ from master data only in spelling conventions (`&` / `and`, `Co.` / `Company`, `Ltd.` / `Limited`, full stops).

### 2.2 Facts about our own data

- `Bound` is the only status that counts as a sale. `policy_number` is populated exactly when a quote has at least one bound line.
- Status mix hardly changes with quote age, so `Quoted` and `Submitted` are treated as not bound.
- Headline rates: 59.3% of quotes have at least one bound line (9,188 of 15,496); 38.2% of coverage lines are bound (12,992 of 34,010).
- `quoted_premium` includes tax. `net_premium + tax_amount = quoted_premium` on every line. Hong Kong has no tax.
- `rate_percent` equals `quoted_premium / coverage_limit × 100`. Premium does not vary with limit or deductible.
- `insured_registration_no` almost never repeats (15,491 values in 15,496 quotes), and the few repeats have different names. It cannot identify a customer.
- Each market uses one industry code per `industry_label`. There are eight labels and five product lines.
- Columns known only after the outcome: `status`, `days_in_funnel`, `policy_number`, `quote_status_overall`. They are never model features.

## 3. Pipeline

```
 competitor_docs/                         master workbook
       │                                         │
 [1] ingest & route                              │
       │ text or image per document              │
 [2] extract (language models)                   │
       │ document objects with offer rows        │
 [3] validate & resolve ─────► low-confidence report
       │ accepted rows                           │
 [4] normalise & match ◄─────────────────────────┤
       │ canonical competitor table              │
 [5] market price model                          │
       │ reference premium per risk              │
 [6] win model ◄─────────────────────────────────┘
       │ price-response curve, line probabilities
 [7] simulate & report  ─────► tables, figures, cost report
```

Evaluation code sits beside the pipeline and never feeds values into it: deterministic parsers, a rendered image benchmark, the model bake-off and auditor calibration.

### 3.1 Stage 1: ingest and route

- Walk `competitor_docs/` recursively. Do not hardcode folder names.
- `doc_id` is the first 12 hex characters of the SHA-256 of the file content. The relative path is stored beside it for traceability only.
- Extract text: PyMuPDF for PDF, python-docx for DOCX (paragraphs and tables in document order, table rows written one per line with ` | ` between cells), openpyxl for XLSX (one line per row), plain read for TXT.
- Route to `text` if the extracted text has at least 50 non-space characters, otherwise `vision`. Image files always route to `vision`.
- For an image-only PDF, take the embedded image at its native size. If no single embedded image exists, render the page at 200 DPI. Never downscale.
- Output: `outputs/ingest/manifest.jsonl`, one record per document with `doc_id`, `relative_path`, `route`, `n_chars`, `n_pages`, image size, and the path of the stored text or image.

### 3.2 Stage 2: extract

One call per document per reader. The model returns one document object.

**Document object**

| Field | Type | Meaning |
|---|---|---|
| `doc_type` | enum or null | `renewal_notice`, `policy_schedule`, `quotation`, `broker_comparison` |
| `total_base_premium` | number or null | Printed sum of section premiums before tax and fees |
| `tax_amount_printed` | number or null | Printed GST or SST amount |
| `previous_policy_number` | text or null | Renewal notices only |
| `visible_refs` | list of text | Every section number or quote reference visible in the document, in order |
| `rows` | list of offer rows | One per offer |

**Offer row.** Every field may be null in the validated object.

| Field | Type | Meaning |
|---|---|---|
| `source_ref` | text | `Section N` on templates, the printed `Quote Ref` on comparison sheets, `row_1` on single quotes |
| `insurer_name_raw` | text | As printed, original script |
| `insurer_name_en` | text | Only if the document prints an English name |
| `insured_name_raw` | text | As printed |
| `country_printed` | enum | `HK`, `MY`, `AU`, only if printed |
| `currency` | enum | `HKD`, `MYR`, `AUD` |
| `product_line` | enum | `Property / Fire`, `Workmen's Compensation`, `Public Liability`, `Business Interruption`, `Burglary` |
| `premium` | number | Annual premium of this row as printed |
| `tax_basis_printed` | enum | `pre_tax` if the document adds tax after this figure, `tax_inclusive` if it says so, otherwise `not_stated` |
| `limit` | number | Sum insured or limit of liability of this row |
| `deductible` | number | Excess or deductible of this row |
| `date_raw` | text | The date as printed |
| `date_type` | enum | `coverage_start`, `effective`, `valid_from` |
| `raw_industry_text` | text | Business description or industry line as printed |
| `industry_code_printed` | text | A PIAM code if printed |
| `industry_label` | enum | One of the eight master-data labels, chosen from `raw_industry_text` |
| `broker_name` | text | As printed |
| `uncertain_fields` | list of field names | Fields with unclear or conflicting evidence |

The schema is flat: no unions other than null, no nested definitions beyond the list of rows, dates as text. The Claude API accepts at most 16 union-typed fields, fewer than the nullable fields above. On the wire, therefore, only numbers use null; absent text is `""` and an absent choice is `not_printed`. Code turns both into null on receipt, so every later stage sees null. One schema serves all three vendors.

**Prompt.** One prompt is shared by every vendor and versioned (`prompt_version`). It states:

1. Copy values as printed. Do not compute, convert or correct. For anything absent or unreadable return null for a number, `""` for text and `not_printed` for a choice. List a field in `uncertain_fields` only when evidence is unclear or conflicting.
2. Return amounts as plain numbers.
3. Return the date exactly as printed and say which kind of date it is. Use the start of the insurance period, or the quote's effective or valid-from date.
4. In multi-section documents, return one row per section with that section's own premium, total sum insured or limit, and excess. Ignore item breakdowns, clause sub-limits, employee earnings tables, tax lines, fees, document totals, the Debit Note, the Payment Remittance, the Renewal Due Date and the date of issue.
5. In comparison sheets, return every row in order with its printed quote reference, including two rows from the same insurer.
6. List every visible section number or quote reference in `visible_refs`.
7. Choose `industry_label` from the business description, never from the company name.
8. Labels may be in English, Malay or Traditional Chinese. Map product names to the five English product lines.

The prompt contains no text from the supplied documents. The model never sees a file name or folder.

**Model input.** Text route: the stored text, complete, in one call. Vision route: the stored image at full size. A truncated input or output is recorded and the document is treated as failed.

### 3.3 Stage 3: validate and resolve

**Derived fields**, computed by code before any comparison:

- `effective_date`: `date_raw` parsed to ISO. Slash dates are day/month/year.
- `country`: `country_printed`, or derived from `currency` (`HKD`→`HK`, `MYR`→`MY`, `AUD`→`AU`) with `country_source` set to `printed` or `currency_derived`. A conflict between the two is a hard-gate failure.
- `tax_basis`: `tax_basis_printed`, except that Hong Kong rows become `tax_exempt`.

**Hard gates.** A row that fails is excluded. A model vote cannot override a hard gate: a row is accepted only if at least two of the three readings of it pass, and the resolved row passes too.

- The document object parses against the schema.
- `source_ref` values are unique and equal to `visible_refs`. With three readers, a reference that any of them duplicated is excluded, and one that any of them saw but not all returned is excluded and reported. A returned reference must be listed in `visible_refs` by at least two of them.
- `premium > 0`, `limit > 0`, `0 ≤ deductible < limit`.
- `currency` matches `country`. `product_line` and `industry_label` are valid enum values.
- `effective_date` parses.
- Offers from numbered sections only: the premiums sum to `total_base_premium`, and the tax basis is `pre_tax` or `tax_exempt`. Numbered sections identify a template whatever document type the model reports; with three readers, a section counts only if two of them saw it. In a text document that the parser knows to be a template, only numbered sections are accepted.

**Dataset-specific diagnostics.** These hold in this synthetic dataset and are not general insurance rules. A failure is recorded as a warning and never excludes a row by itself.

- `limit` is one of 500,000, 1,000,000, 2,000,000, 5,000,000.
- `deductible` is one of 1,000, 2,500, 5,000, 10,000.
- `premium` is a multiple of 100.
- Premium divided by limit lies between 0.0005 and 0.20.
- The standardised insured name exists in master data.

**Critical fields** for comparing two reads of the same row: `source_ref`, canonical insurer, standardised insured name, `product_line`, `currency`, `country`, `premium`, `limit`, `deductible`, `effective_date`, `industry_label`, `tax_basis`. Row count and the set of `source_ref` values are compared first. Rows are aligned by `source_ref` only. Values from different rows are never merged.

**Resolution on the vision route.** Each document is read blind by three readers, one from each vendor.

| Situation | Outcome | Status |
|---|---|---|
| Three reads agree on all critical fields and hard gates pass | Accepted | `accepted_unanimous` |
| Two reads agree, one differs, on any critical field of a row | The auditor is called for that row. Accepted only if the auditor picks the majority value for every disputed field and hard gates pass | `accepted_majority_audited` or `excluded_audit_veto` |
| No two reads agree on a critical field | Excluded | `excluded_no_majority` |
| Reads disagree on the set of `source_ref` values | The rows whose reference is not in all three reads are excluded; if no reference is shared, the document is excluded | `excluded_alignment` |
| A hard gate fails | Excluded | `excluded_hard_gate` |

**Resolution on the text route.** One reader extracts. The rows are accepted (`accepted_text_validated`) if hard gates pass and, where a deterministic parser covers the document, every critical field equals the parser's value. Otherwise the document is escalated: two further readers from the other vendors read the same text and the vision-route rules apply.

The final table always holds values produced by language models. Parser values are used only to trigger escalation and to score.

**The auditor.** One call per disputed row. It receives the source (text or image), the row's `source_ref`, and for each disputed field the candidate values in a seeded random order without model names. It returns, per field, the chosen candidate, `neither` or `cannot_tell`, with the text it read as evidence, and the list of references it can see in the document. The auditor can only confirm the majority value. It cannot introduce a value. A numbered reference that only the auditor sees is reported as an excluded row.

Outputs: `outputs/extract/accepted_rows.parquet`, `outputs/extract/low_confidence_report.csv` (excluded and missing rows, with reason and differing values), `outputs/extract/accepted_with_uncertainty.csv` (accepted rows in which the reader marked a field as uncertain), and `outputs/extract/resolution_summary.json` (counts by status and route, with missing and surplus offers). Text offers are reconciled by reference with the parser's list. For the images only the total of 43 is known, so a missed and an invented offer would cancel out.

### 3.4 Stage 4: normalise and match

- **Standardise names** (insurer and insured): lower-case; `&` → `and`; remove punctuation; map `co` → `company`, `ltd` → `limited`; collapse spaces. Legal suffixes and words such as `holdings` and `group` are kept. Non-Latin names are kept as they are.
- **Canonical insurer**: rows are grouped by standardised insurer name within country. A Chinese-only insurer is its own competitor.
- **Insured match**: build a lookup from `Quotes` with one row per (`country`, standardised name, `industry_label`) holding `sme_size_band`. The join from competitor rows is many-to-one and the row count must not change.

| `match_status` | Condition | Effect |
|---|---|---|
| `unique` | Name and industry match one lookup row | `sme_size_band` assigned |
| `industry_conflict` | Name matches, no lookup row has the document's industry | Document's `industry_label` kept; no size band |
| `unmatched` | Name not found | No size band |

- **Benchmark eligibility**: valid `country`, `product_line`, `industry_label` and `premium`. An insured match is not required.
- **Comparable premium basis**: rows with `tax_basis` of `pre_tax` or `tax_exempt` form the primary set and are compared with our `net_premium`. Rows with `not_stated` are held out for a sensitivity run.

Output: `outputs/competitor_offers.parquet`.

### 3.5 Stage 5: market price model

- **Target**: log of competitor premium on the primary set.
- **Features**: one-hot `country`, `product_line`, `industry_label`. Ridge penalty chosen by cross-validation grouped by standardised insured. No insurer terms.
- **Output**: a reference premium for every (`country`, `product_line`, `industry_label`) with the number of supporting rows in that cell. Cells with fewer than three rows are marked weakly supported.
- **Reported checks**:
  - Out-of-fold mean absolute percentage error, against a country × product median baseline.
  - Size test: add `sme_size_band` for rows with a `unique` match and report its coefficients. The expected result is no size effect in competitor prices.
  - Insurer test: Kruskal-Wallis on residuals by insurer within country, reported as a finding with sample sizes. No ranking of insurers.
  - Sensitivity: refit including `not_stated` rows, and compare references with our gross premium.

An **internal benchmark** is also computed from our own data: median `net_premium` by `country` × `product_line` × `industry_label`. In cross-validation it is computed on training folds only.

### 3.6 Stage 6: win model

- **Unit**: coverage line. **Label**: 1 if `status` is `Bound`, else 0, on all 34,010 lines.
- **Relative price**: `log(net_premium / reference)`, computed once with the document-based reference and once with the internal benchmark.
- **Our own price structure**: an OLS of `log(net_premium)` on cell, `sme_size_band` and `channel` reports the size and channel loadings that we apply. The size loading is repeated in the additive form used for competitor offers.
- **Logistic model**: controls `country`, `product_line`, `industry_label`, `channel`, `sme_size_band`, `renewal_flag`, `number_of_coverages`; two price terms, `min(0, r − k)` and `max(0, r − k)` where `r` is relative price and `k` is a knot; the above-knot term interacted with `sme_size_band` and `channel`. The knot is chosen per country on training folds from a grid of −0.15 to 0.15 in steps of 0.01, because the pre-tax basis shifts price level by country.
- **Gradient-boosted trees** (`HistGradientBoostingClassifier`) on the same controls plus `coverage_limit`, `deductible`, `loading_pct`, `discount_pct`, `commission_pct`, `claims_count_prior_3yrs`, `loss_ratio_pct_prior`, `client_tenure_years`, `lead_source`, `payment_term`, `discount_scheme` and relative price. Used to check that the logistic form is not missing structure.
- **Validation**: five folds grouped by `quote_id`, fixed seed, fold assignment saved. Report AUC, log loss, Brier score and a ten-bin calibration table for four feature sets: controls only; controls plus internal relative price; controls plus document-based relative price; controls plus both.
- **Quote level**: `P(at least one bind) = 1 − Π(1 − p_i)` over a quote's lines. Report predicted against observed conversion overall and by number of coverages.
- **Robustness**: refit on `Bound` vs `Lapsed` plus `Quoted`, and on `Bound` vs `Lapsed`, and report the price slopes as a range.

### 3.7 Stage 7: simulate and report

All results here are associations from observational data and are worded as hypotheses for a pilot.

- **Price-response table**: bind rate by relative-price band, overall and by `sme_size_band` × `channel`.
- **Segment table**: for each `channel` × `sme_size_band`, number of lines, mean relative price, share more than 10% above reference, bind rate, and bind rate when at or below reference.
- **Review queue**: for thresholds of 5%, 10% and 15% above the document-based reference, the number of quotes and lines flagged, split by whether the cell is weakly supported, the conversion of flagged quotes beside unflagged quotes with the same number of lines, and a comparison with flags from the internal benchmark (both, internal only, document only, neither) with observed bind rates.
- **Scenario**: flagged lines repriced to the reference, never below it. Report the modelled change in bound lines, in quote-level conversion through the roll-up, and in expected bound net premium per currency.
- **Non-price gaps**: bind rate at or below reference by channel and by product line, and a logistic model that controls for price, size, country and industry.
- **Premium conversion** per currency, never pooled.
- **Cost report** from the usage ledger: calls, tokens and cost by phase (bake-off, calibration, production) and by model; estimated cost of a fresh production run; replay cost of zero.

Figures are written to `outputs/figures/` and tables to `outputs/tables/`.

## 4. Evaluation without human labels

| Evidence | Covers | What it supports |
|---|---|---|
| Rule parser for templates, checked by the section-sum rule | 154 documents, 350 offers | Field accuracy on the text route |
| Key-value reader for single-page text quotes | 17 documents, 17 offers | Field accuracy on the text route |
| Rendered benchmark: known quotes drawn as images in printed, handwriting-style and Chinese-labelled variants, plus comparison tables, clean and degraded | Generated | Field accuracy on the vision route; behaviour under rotation, noise and compression |
| Hard gates and diagnostics on the 29 real images | 43 offers | Validity, not accuracy |
| Blind agreement between vendors on the 29 real images | 43 offers | Agreement, never called accuracy |
| Planted-error calibration of the auditor on rendered images | Generated | How often the auditor catches an error or wrongly vetoes |

There is no measured accuracy on the 29 real images. A premium misread identically by three vendors would be accepted, and one misread by two would be if the auditor makes the same mistake. This is stated wherever results are reported.

### 4.1 Model selection

Six candidates: one low-cost and one flagship model from each vendor. Rules are fixed before any run.

| Role | Gate | Ranking after the gate |
|---|---|---|
| Text reader | Zero row errors and zero critical-field errors against parser truth on a 25-document slice (17 single quotes, 8 templates) | Cost |
| Vision readers, one per vendor | Zero row errors and zero critical-field errors on clean rendered images | Accuracy on degraded renders, then diagnostic pass rate on the real images, then cost. The flagship model is tried only if the low-cost model fails the gate |
| Auditor | One of the three vision readers | Planted-error counts on rendered images |

Low-cost models are tried first on text. Flagship models run on text only if no low-cost model passes. If none of the six passes, the one with the fewest errors reads text and the failure is reported, because production compares every text document with a parser and escalates any difference. The gates also require that production would not reject a document. Real images are read only by the selected readers and by models still tied after the degraded renders. If no model from a vendor passes the vision gate, that vendor's best model is still used as a reader and the failure is reported.

### 4.2 Auditor calibration

About 20 rendered cases per finalist. Half carry one planted error: one digit of the premium changed; premiums swapped between two rows; limit or deductible replaced by another valid value; day and month swapped; insurer or product replaced by another from the same market; a row dropped from a comparison table; an industry label taken from the company name. A planted error counts as caught only when the auditor chooses the true value or lists the missing row. The auditor is the finalist with the highest sum of the share of errors caught and the share of clean fields confirmed, so that rejecting everything does not win. A finalist that gave no usable answer cannot be chosen, and production does not start until this has succeeded. Reported per finalist: errors caught out of planted, false contradictions out of clean fields, wrong picks and abstentions, with the number of distinct source quotes. This is a screening exercise and no reliability guarantee is claimed.

## 5. Runtime infrastructure

### 5.1 Configuration

- `config.yaml` is committed and holds no secrets: candidate model IDs per vendor and tier, prices per model with the date they were read, thresholds, seeds, concurrency, paths. Model IDs and prices come from each vendor's official documentation. A placeholder value makes live mode refuse to start.
- `.env` holds API keys and is git-ignored. `.env.example` lists the variable names.
- `run_manifest.json` is written by each run and committed: selected model per role, prompt and schema versions, request settings, seeds, fold assignments, input hashes.

### 5.2 Language-model interface

One function for all vendors: given vendor, model, prompt, schema and a text or image payload, return the parsed object, the raw response and usage. Each vendor adapter uses that vendor's own structured-output mechanism. Requests run with bounded concurrency (4 workers) and exponential backoff on rate-limit and server errors, at most 3 attempts. `budget_usd` in `config.yaml` limits total spending: before each attempt, retries included, a cautious estimate of the most it could cost is set aside, and the run stops if the total could pass the limit. A lost request counts at that estimate. A lock file allows one live run at a time, except on Windows.

### 5.3 Cache and replay

- Cache key: SHA-256 of the canonical JSON of vendor, model, prompt ID and version, schema version, request settings and the hash of the payload.
- Each entry stores the request metadata, raw response, parsed object, usage and timestamp. No keys or headers. Writes are atomic.
- **Replay is the default mode.** A cache miss stops the run and names the document and role. Live calls happen only with an explicit flag.
- The cache is committed, so the full pipeline runs on a fresh clone with no API keys and reproduces the reported numbers.

### 5.4 Usage ledger

One line per live attempt in `cache/usage_ledger.jsonl`: request ID, phase, role, vendor, model, input tokens (with cache reads and writes separated) and output tokens, latency, attempt number, outcome, price used and cost. Replays add nothing.

## 6. Repository layout

```
README.md
pyproject.toml   uv.lock   .python-version
config.yaml      .env.example
src/competesignal/
  cli.py            command-line entry point
  config.py         settings loading and validation
  ingest.py         stage 1
  schema.py         document object, offer row, enums
  prompts.py        extraction and audit prompts, versions
  llm/              vendor adapters, cache, ledger, retry
  extract.py        stage 2
  resolve.py        stage 3: derived fields, gates, alignment, resolution, audit
  normalise.py      stage 4
  master.py         workbook loading and assertions
  benchmark.py      stage 5
  winmodel.py       stage 6
  simulate.py       stage 7
  report.py         tables, figures, cost report
eval/
  rule_parser.py    template parser
  kv_reader.py      single-page text reader
  render.py         rendered benchmark and degradations
  bakeoff.py        candidate runs, scoring, selection
  calibrate.py      planted errors, auditor scoring
tests/
cache/              committed model responses and usage ledger
outputs/            generated tables, figures, reports
data/candidate_package/
docs/
slides/
```

## 7. Commands

| Command | Action |
|---|---|
| `uv run --locked competesignal run` | Full pipeline in replay mode |
| `uv run --locked competesignal run --live` | Full pipeline, calling models on cache misses |
| `uv run --locked competesignal <stage>` | The pipeline up to one stage: `ingest`, `extract` (which includes resolution), `normalise`, `benchmark`, `winmodel`, `simulate`, `report` |
| `uv run --locked competesignal eval <name>` | `parsers`, `render`, `bakeoff`, `calibrate` |
| `uv run --locked competesignal smoke --live` | One text and one image document through all three vendors |
| `--limit N` | With `ingest` or `extract`: only the first N documents |

## 8. Known limits

- Competitor offers cannot be linked to a specific quote of ours. They inform a segment reference, not a head-to-head result.
- Brokers choose what to upload. The documents are not a random sample of the market.
- About 400 offers spread over 120 country × product × industry cells. Many cells are thin.
- The tax basis of the 60 single-page and comparison-sheet offers is not stated. Those from Hong Kong count as tax-exempt, because there is no such tax there. The others are used only as a sensitivity check.
- A misreading shared by all three readers, or an offer that all of them miss in an undisputed document, cannot be detected.
- The win model separates bound from unbound lines only modestly (AUC about 0.62 in exploration). It supports a price-response curve, not line-by-line prediction.
- Loss cost is not observable in this data, so nothing here measures profit. Any price change must respect a technical-rate and commission floor.
- Clauses, sub-limits and exclusions are not extracted. A manual terms check is needed before acting on a price gap for an individual quote.
- The data is synthetic. Some patterns, such as the status mix and ancillary lines binding without Property / Fire, reflect how it was generated.
