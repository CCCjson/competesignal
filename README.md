# Competitor quote intelligence

How can we improve our quote-to-bind rate, using 200 competitor documents uploaded by brokers and our own quote data?

This repository reads the documents with language models, turns them into a market price reference, and tests how our price against that reference relates to binding. One command reproduces the extraction, the model findings and the costs from cached model answers, without API keys. Two more replay the model tests.

## Findings

| Finding | Evidence |
|---|---|
| 59.3% of quotes bind at least one line. 38.2% of coverage lines bind. | 9,188 of 15,496 quotes; 12,992 of 34,010 lines |
| We charge medium-sized businesses more than micro businesses for the same type of risk. The competitor offers we have show no detectable difference. | Ours +13.7% (95% interval 13.3 to 14.0), 34,010 lines. Competitors +0.0% (-2.5 to +2.6), 371 offers. Ours is still +13.7% in the simpler model used for the competitors |
| We also quote more through brokers than through web self-service, but the difference does not cover the commission. | +8.2% before tax, same type of risk and size. Commission averages 15.1% of the premium including tax. With commission deducted from the pre-tax premium, a broker line is 9.2% lower than a web line (95% interval 8.9 to 9.5) |
| Medium and micro businesses had similar past claims on average. | Prior loss ratio 30.0% and 30.6%; 0.60 and 0.61 claims per coverage line in three years |
| Lines priced far above the market reference rarely bind. | Between 42% and 46% in each price band at or below the reference, 34% at up to 10% above it, 23% at 10% to 20% above it, 15% (250 of 1,620) beyond that |
| The two loadings meet in broker-assisted quotes for medium businesses. | 42% of the 3,765 lines are more than 10% above the reference. Those 1,590 lines bind at 20%, against 48% for the 1,160 lines at or below it. The whole segment binds at 33% |
| Two gaps remain among lines at or below the reference. | Mobile App lines bind at 39%, against 44% on the web and 51% through brokers. Property / Fire binds at 41%, other products at 45% to 48%. Both gaps hold after controlling for price, size, country and industry |

"Same type of risk" means the same country, product line and industry. All findings are associations in past data.

Some figures are not among the tables the pipeline writes:

- The average commission and the past-claims averages are plain means over coverage lines, from `commission_pct`, `loss_ratio_pct_prior` and `claims_count_prior_3yrs`.
- The 9.2% is an estimate. It refits `loadings_table` in `src/competesignal/winmodel.py` on the log of `net_premium - commission_amount`, over all 34,010 quoted lines. It leaves out other selling costs, so it does not compare the profit of the two channels.

### Proposed actions

1. **Review the size loading**, starting with broker-assisted quotes for medium businesses, where the price gap is widest.
   - Ask the pricing team what the loading pays for. Past claims do not settle it: a loss ratio is relative to premium, so similar ratios do not show that the loading is too high.
   - Do not cut the broker loading across the board. It already falls short of the commission.
   - Keep any new price above the technical rate and the commission floor.
2. **Pilot an underwriter review queue** for lines more than 10% above the reference. Start where the reference rests on three or more competitor offers: 3,452 lines in 3,016 quotes, across all channels.
   - These lines bind at 20%.
   - The quotes that hold them convert at 53%. Quotes with no line over 10%, and the same number of lines, convert at 67%.
   - Assign whole quotes at random to review or usual practice, balanced by channel and size. Report the 852 broker-assisted quotes for medium businesses separately.
   - Judge the pilot by quote conversion. Also track bound premium before tax and after commission per quote, by currency, so that a gain in conversion is not bought with lower income.
   - The pilot measures the effect of offering a review. It does not show which single discounts are profitable.
   - The other 1,757 lines over 10% wait until more competitor offers arrive.
3. **Read competitor documents when a broker uploads them**, so that the reference is available while the quote is still open.
4. **Look into Mobile App and Property / Fire** separately. The data does not show why they bind less.

If all 5,209 lines over 10% had been priced at the reference, the model puts quote conversion at 62.4%, against 59.1% from the same model at current prices. The observed rate is 59.3%. This is not a forecast for the review queue, because a review does not reprice every line. It assumes that the link between price and binding is causal, and it ignores loss cost.

## Run it

You need [uv](https://docs.astral.sh/uv/). Python 3.12 and the pinned packages are installed on the first run.

```
uv run --locked competesignal run
```

This replays the stored model answers, rebuilds the models and writes tables and figures to `outputs/`. It takes about a minute, sends nothing and costs nothing.

| Command | Action |
|---|---|
| `uv run --locked pytest` | Tests |
| `uv run --locked competesignal eval parsers` | Check the parsers that supply the known answers |
| `uv run --locked competesignal eval bakeoff` | Replay the model selection |
| `uv run --locked competesignal eval calibrate` | Replay the auditor test. Run it after `bakeoff` |
| `uv run --locked competesignal run --live` | Call the models for anything not in the cache |

Live mode needs keys from three vendors. Copy `.env.example` to `.env` and fill it in. `budget_usd` in `config.yaml` limits total spending. Before each attempt, retries included, a cautious estimate of its highest cost must still fit.

## How it works

1. **Ingest.** 171 documents contain text. 29 are images or scans.
2. **Extract.** Language models return one record per offer in a fixed schema, copied as printed. Code does the date parsing, tax basis and matching.
3. **Resolve.**
   - Text: one low-cost model reads each document. The result is compared with a rule-based parser, and any difference sends the document to two more models.
   - Images: one model from each of three vendors reads without seeing the others. If one differs, an auditor model must confirm the majority value. Otherwise the row is dropped and counted.
4. **Match** offers to our customers by name and industry.
5. **Market price model.** Ridge regression on country, product and industry, fitted on the 371 offers whose price is comparable before tax: 244 from Australia and Malaysia that state a pre-tax premium, and 127 from tax-free Hong Kong. The other 39 do not state the tax basis and are used only as a sensitivity check.
6. **Win model.** Logistic regression with a change of slope near the reference price, cross-validated by quote.
7. **Simulate and report.**

No step needs manual labelling. [docs/architecture.md](docs/architecture.md) has the full design.

## Which models, and how well they read

| Role | Model | Test result |
|---|---|---|
| Text reader | GPT-6 Luna (`gpt-6-luna`) | No error in 445 fields, at the lowest cost of three |
| Image reader | Claude Haiku 5.5 (`claude-haiku-5-5`) | No error in 307 fields on clean images or 262 on degraded ones |
| Image reader and auditor | GPT-6.3 Astra (`gpt-6.3-astra`) | Same. As auditor it caught 10 of 10 planted errors and confirmed 31 of 31 correct values |
| Image reader | Gemini 3.5 Flash-Lite (`gemini-3.5-flash-lite`) | One error in 307 fields on clean images, none in 262 on degraded ones. It failed the zero-error rule |

Low-cost models were tried first, and a flagship model only where the low-cost one made a mistake. Gemini 4 Carbon (`gemini-4-carbon`) should have been tested after Flash-Lite failed, but the API key used had no quota for it.

In production, all 410 expected offers were accepted. The 367 text offers match the parser on every critical field. For the 43 image offers there is no independent answer: the three vendors agreed on every critical field, which is evidence but not proof. The auditor was therefore never needed in production. Readers marked a field as uncertain in 12 accepted offers, listed in `outputs/extract/accepted_with_uncertainty.csv`.

How the answers for these tests were made:

- Text: the parsers were written for these documents. Industry labels come from a fixed list of the 23 business descriptions that occur in them.
- Images: 20 clean images drawn from 17 known quotes, and 16 degraded ones from 9 quotes.

The rules were written down before the runs. See `outputs/eval/selection.md` and `outputs/eval/calibration.md`.

## Runtime cost

| | USD |
|---|---|
| One fresh production run, 200 documents | 0.84 |
| Model selection and auditor test, once | 1.94 |
| Replay from the cache | 0.00 |

Some answers from model selection are reused in production, so the first two lines overlap. Everything spent while building came to USD 2.08 at list prices. The ledger also holds 543 failed attempts:

- 421 to Gemini 4 Carbon, refused for lack of quota.
- 120 to Gemini 3.5 Flash-Lite, refused by a rate limit or an overloaded service.
- 2 to Claude Haiku 5.5 in the first connection test, rejected as invalid and recorded at zero cost.

The 541 Gemini failures reported no usage, so the cost table counts them as unknown cost and does not price them. Details are in `outputs/tables/cost_*.csv`, at prices read on 19 December 2026.

## Limits

- Brokers choose what to upload, so the documents are not a random sample of the market.
- Offers are thin: 58 of 120 combinations of country, product and industry have fewer than three comparable offers, and 15 have none. The price model fills those in.
- Competitor offers cannot be linked to a specific quote of ours. They give a reference for a type of risk.
- The document-based reference does not predict binding better than our own median prices (AUC 0.624 and 0.625). What it adds is outside evidence on the size loading. At the 10% threshold, 4,774 of the 5,209 lines are also flagged by our own medians.
- The win model separates bound from unbound lines only modestly. Use it for price response, not for single quotes.
- The data holds past claims counts and loss ratios, but not the expected loss cost of a quote, so nothing here measures profit. Policy clauses and sub-limits are not compared.
- The data is synthetic, and all company names are fictional.

## Use of AI tools

| Tool | Used for |
|---|---|
| Claude Code | Discussing the design, writing the code and documents |
| ChatGPT and Codex | Reviewing the design and the code |
| Gemini | Reviewing the design and the code |

The decisions were mine, and I overrode the assistant several times. Two examples:

- Claude proposed that I check extraction answers by hand. I rejected that and asked for a fully automated pipeline. Known answers now come from parsers and from images drawn from known quotes.
- Claude proposed testing all six models on every image for about USD 17. I rejected the cost. Low-cost models now go first, under a hard budget.

[docs/decision_log.md](docs/decision_log.md) lists the main decisions.

## Repository

| Path | Content |
|---|---|
| `src/competesignal/` | The pipeline |
| `eval/` | Parsers, drawn test images, model selection, auditor test |
| `tests/` | Tests |
| `cache/` | Stored model answers and the usage ledger |
| `outputs/` | Tables, figures and evaluation reports |
| `data/candidate_package/` | The supplied data, unchanged |
| `slides/` | The slide deck |
| `docs/` | `architecture.md`, the full design, and `decision_log.md`, the main decisions |
| `config.yaml` | Models, prices, request settings and the budget |
| `run_manifest.json` | Input hashes, versions and settings of the last run |
