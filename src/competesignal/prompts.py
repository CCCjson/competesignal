"""Prompts shared by every vendor. Any change to a text needs a new version."""

EXTRACT_PROMPT_ID = "extract"
EXTRACT_PROMPT_VERSION = "2"
EXTRACT_PROMPT = """\
You read one insurance document uploaded by a broker and return every offer in it using the given schema. An offer is one insurer's price for one line of cover.

General rules
1. Copy values as printed. Do not compute, convert, translate or correct anything. The only exceptions are the choice fields and rule 2.
2. Return amounts as plain numbers without currency signs or thousands separators.
3. If a value is absent or unreadable, return null for a number, "" for text and "not_printed" for a choice. Never guess.
4. List a field name in uncertain_fields only when its evidence is unclear or conflicting, not when it is simply absent.
5. Labels may be in English, Malay or Traditional Chinese. Map the product to the closest of the five product lines.

Rows
6. In a document with numbered sections, even if there is only one, return one row per section with that section's own premium, its total sum insured or limit, and its excess. Set source_ref to "Section N".
7. In a comparison table, return every row in the printed order, including two rows from the same insurer. Set source_ref to the printed quote reference.
8. Only if an offer has neither a section number nor a quote reference in a table, set source_ref to "row_1".
9. List in visible_refs every section number or quote reference you can see, in the same form as source_ref and in order. If there is none, return ["row_1"].
10. Ignore item breakdowns, clause sub-limits, employee earnings tables, tax lines, fees, document totals, the debit note, the payment remittance, the renewal due date and the date of issue. None of these is an offer.

Fields
11. doc_type: renewal_notice, policy_schedule, broker_comparison for a table of several insurers' quotes, or quotation for a single quote.
12. total_base_premium: only the total of section premiums before tax and fees, and only if the document prints such a total. A single offer's annual premium is not a total. tax_amount_printed: only a printed tax amount.
13. insurer_name_raw: the insurer as printed, in its original script. insurer_name_en: the English name, only if one is printed.
14. country_printed: only if a country or territory is printed. Do not infer it from the currency, a name or an address.
15. tax_basis_printed: pre_tax if the document adds tax after this premium, tax_inclusive if it says tax is included, otherwise not_stated.
16. date_raw: the date exactly as printed. Use the start of the insurance period, or the quote's effective or valid-from date, and say which in date_type.
17. raw_industry_text: the business description or industry as printed, without any code. industry_code_printed: an industry code, only if printed.
18. industry_label: choose from the business description, never from the insured's name.
"""

AUDIT_PROMPT_ID = "audit"
AUDIT_PROMPT_VERSION = "1"
AUDIT_PROMPT = """\
You check one row of data that was read from the insurance document below. Different readings of the row disagree. For each listed field, decide from the document itself which candidate is right.

Rules
1. Look only at the row or section named as the reference. Do not use values from another row.
2. For each field return its name, one choice and the evidence. The choice is the letter of a candidate, "neither" if the document shows something else, or "cannot_tell" if it is unreadable or absent.
3. The evidence is the exact text you read in the document for that field.
4. The candidates are in random order. Do not assume that any of them is right.
5. Candidate names are lower-case with standard spellings: "and" for "&", "company" for "Co", "limited" for "Ltd", no punctuation. Dates are year-month-day. Slash dates in the document are day/month/year. Amounts are plain numbers.
6. country may be derived from the currency. tax_basis is pre_tax if the document adds tax after the premium, tax_inclusive if it says tax is included, tax_exempt for Hong Kong, otherwise not_stated. industry_label must fit the business description, not the insured's name.
7. Also return visible_refs: every section number or quote reference you can see in the document, in order, written as "Section N" or as printed. If there is a single offer without a reference, return ["row_1"].
"""
