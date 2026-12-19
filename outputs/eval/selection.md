# Model selection

## Rules, fixed before any run

Counting

- Rows are aligned by `source_ref` only. Missing, extra and duplicate rows are row errors. A
  document without a usable answer (vendor error, refusal, truncation, invalid output) counts
  all its rows as missing.
- Critical fields are compared on aligned rows after the derivations of production code. A
  field that the truth leaves empty is not scored.
- `industry_label` is scored once per distinct business description per document.
- Accuracy on degraded renders is correct critical fields over all scoreable fields of the
  expected rows. A missing row scores nothing, and an extra or duplicate row adds a full row of
  fields to the denominator, so a model cannot gain by dropping or inventing rows.
- The diagnostic pass rate on real images is passed checks over five checks for each of the 43
  expected offers, or for each row returned if there are more. Only rows that pass the hard gates
  earn checks, and at most 43 rows do.
- Cost is the billed usage of a model's answers on the slice at the prices in `config.yaml`.

Text reader

1. Gate: zero row errors and zero critical-field errors on the 25 text documents, and no document
   that production would reject for its references or section sum.
2. Low-cost models run first. Flagship models run only if no low-cost model passes.
3. Among models that pass: lowest cost on the slice.
4. If none of the six passes: fewest row errors, then fewest field errors, then lowest cost. The
   failure is reported. Production compares every text document with the parser in any case.

Vision readers, one per vendor

1. Gate: the same on the clean rendered images.
2. The low-cost model is tried first. Only if it fails does the vendor's flagship model read the
   clean images, so a flagship is not compared with a low-cost model that passes.
3. A model that passes goes on to the degraded renders. If neither passes, the one with the fewest
   row errors, then the fewest field errors, goes on (both, if they tie) and the failure is
   reported.
4. Among those: highest accuracy on degraded renders, then highest diagnostic pass rate on the
   real images, then lowest cost on the clean rendered images.
5. The real images are read only by the models still in the lead after the degraded renders.

Auditor

1. Provisional: the best of the three vision readers by fewest row errors and then fewest field
   errors on clean renders, then as in step 4 above.
2. Final: decided by the planted-error calibration, which has its own report.

Remaining ties: vendor in the order anthropic, openai, google, then low-cost before flagship.
Agreement between vendors on the real images is reported and never used to select a model.

## Selected roles

| Role | Model | Gate |
| --- | --- | --- |
| Text reader | gpt-6-luna | passed |
| Vision reader, anthropic | claude-haiku-5-5 | passed |
| Vision reader, openai | gpt-6.3-astra | passed |
| Vision reader, google | gemini-3.5-flash-lite | **failed** |
| Auditor, provisional | claude-haiku-5-5 | see calibration |

No model passed the gate for: Vision reader, google. The least bad model is used and its errors are listed in `score_errors.csv`.

gemini-4-carbon was not evaluated on rendered_clean: the vendor answered none of the 20 requests (error_http_429). Its row errors there do not measure accuracy.

## text: 25 documents from 25 distinct sources

| Model | Usable answers | Row errors / expected rows | Field errors / fields on aligned rows | Correct fields / possible, with row penalty | Cost (USD) |
| --- | --- | --- | --- | --- | --- |
| claude-haiku-5-5 | 25 / 25 | 0 / 42 | 0 / 445 | 445 / 445 | 0.0216 |
| gpt-6-luna | 25 / 25 | 0 / 42 | 0 / 445 | 445 / 445 | 0.0118 |
| gemini-3.5-flash-lite | 25 / 25 | 0 / 42 | 1 / 445 | 444 / 445 | 0.0406 |

## rendered_clean: 20 documents from 17 distinct sources

| Model | Usable answers | Row errors / expected rows | Field errors / fields on aligned rows | Correct fields / possible, with row penalty | Cost (USD) |
| --- | --- | --- | --- | --- | --- |
| claude-haiku-5-5 | 20 / 20 | 0 / 28 | 0 / 307 | 307 / 307 | 0.0145 |
| gpt-6-luna | 20 / 20 | 0 / 28 | 1 / 307 | 306 / 307 | 0.0089 |
| gemini-3.5-flash-lite | 20 / 20 | 0 / 28 | 1 / 307 | 306 / 307 | 0.0311 |
| gpt-6.3-astra | 20 / 20 | 0 / 28 | 0 / 307 | 307 / 307 | 0.4393 |
| gemini-4-carbon | 0 / 20 | 28 / 28 | 0 / 0 | 0 / 307 | 0.0000 |

## rendered_degraded: 16 documents from 9 distinct sources

| Model | Usable answers | Row errors / expected rows | Field errors / fields on aligned rows | Correct fields / possible, with row penalty | Cost (USD) |
| --- | --- | --- | --- | --- | --- |
| claude-haiku-5-5 | 16 / 16 | 0 / 24 | 0 / 262 | 262 / 262 | 0.0121 |
| gpt-6.3-astra | 16 / 16 | 0 / 24 | 0 / 262 | 262 / 262 | 0.3870 |
| gemini-3.5-flash-lite | 16 / 16 | 0 / 24 | 0 / 262 | 262 / 262 | 0.0259 |

## real_images: validity checks, not accuracy

No truth exists for these images. A value misread identically by two vendors passes every check here.

| Model | Usable answers | Documents passing hard gates | Rows returned / expected | Diagnostics passed |
| --- | --- | --- | --- | --- |
| claude-haiku-5-5 | 29 / 29 | 29 / 29 | 43 / 43 | 215 / 215 |
| gpt-6.3-astra | 29 / 29 | 29 / 29 | 43 / 43 | 215 / 215 |
| gemini-3.5-flash-lite | 29 / 29 | 29 / 29 | 43 / 43 | 215 / 215 |

Blind agreement between vendors on these images is in `blind_agreement_pairs.csv` and `blind_agreement_readers.csv`.
