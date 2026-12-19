# Auditor calibration

## Rules, fixed before any run

- Every finalist gets the same cases on rendered images. In half of them one error is planted.
- Every case asks about fields with two candidates. On a planted field the wrong value stands for
  the majority and the true value for the minority. On a clean field it is the other way round.
  The auditor is not told which is which.
- A planted value is caught when the auditor chooses the true value, which is always among the
  candidates. A clean field is confirmed when it does the same. A dropped row is caught only when
  the missing reference is in the list of references the auditor sees.
- A false contradiction is a clean field on which the auditor chooses the wrong value or
  `neither`. A wrong pick is any field on which it chooses the wrong value. `cannot_tell`, or no
  usable answer, is an abstention: it is neither a catch nor a contradiction.
- There is no pass mark. The auditor is the finalist with the highest sum of two shares: planted
  errors caught, and clean fields confirmed. Rejecting everything therefore earns no more than
  accepting everything. Ties go to the fewest wrong picks, then the fewest abstentions. A
  remaining tie keeps the provisional auditor, then the vendor order anthropic, openai, google.

This is a screening exercise on a few sources. It does not guarantee reliability.

## Result

20 cases per finalist, built from 17 distinct source quotes.

| Model | Caught / planted | Confirmed / clean fields | False contradictions / clean fields | Wrong picks / fields | Abstentions / fields |
| --- | --- | --- | --- | --- | --- |
| claude-haiku-5-5 | 8 / 10 | 30 / 31 | 1 / 31 | 1 / 40 | 0 / 40 |
| gemini-3.5-flash-lite | 9 / 10 | 31 / 31 | 0 / 31 | 1 / 40 | 0 / 40 |
| gpt-6.3-astra | 10 / 10 | 31 / 31 | 0 / 31 | 0 / 40 | 0 / 40 |

Auditor: gpt-6.3-astra. Provisional choice: claude-haiku-5-5.
