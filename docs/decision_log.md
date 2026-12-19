# Decision log

The main decisions of this project. "Overridden" marks a proposal by an AI assistant that I rejected or changed.

| Topic | Proposal | Decision | Reason |
|---|---|---|---|
| Vendors | One vendor for all documents | **Overridden.** Use three vendors and give each task to the model that does it best in a test | Strengths differ, and independent readers can check each other |
| What counts as a sale | `Bound` is a sale and all other statuses are not | Accepted after I asked for evidence | Policy numbers exist only for quotes with a bound line, and the status mix is nearly the same in every month, so open quotes are not simply recent ones |
| Industry labels | Find the closest label by embedding search | **Overridden.** Ask the language model directly, unless a test shows that it fails | Simpler, and it passed the test |
| Checking extraction | I check answers by hand and settle differences | **Overridden.** No manual labelling anywhere | The pipeline must run without people. Parsers and images drawn from known quotes supply the answers |
| Disagreement between readers | Let a further model choose the value | An auditor may only confirm the majority value. Anything else is dropped and counted | A model should not bring in a value that no majority supports |
| Tax | Compare printed premiums directly | Compare premiums before tax. Offers that do not state the basis are used only as a sensitivity check | Including tax changes our position by up to ten points in Australia |
| Raising low prices | Raise prices on quotes far below the market | Withdrawn after review | The data does not show that it is safe, and loss cost is unknown |
| Retries | Five attempts per request | **Overridden.** Three | Enough with longer waits |
| Cost of model selection | Test all six models on every image for about USD 17 | **Overridden.** Low-cost models first, flagship models only after a mistake, and a hard budget in code | Testing should not cost many times more than running |
