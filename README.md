# Customer Support Early Warning

A prototype for the UNSW DataSoc × Atlassian Datathon 2026 that joins support, customer and product-usage data, and tests whether cancellation and refund requests can be spotted early.

[Live dashboard](https://atlassian-x-unsw-datathon-2026-sq7nrw5yf4opcywsfajzs7.streamlit.app/) · Python, pandas, scikit-learn, Streamlit

![Dashboard](dashboard.png)

**Result in one line:** the available data does **not** predict these requests (ROC-AUC about 0.51, where 0.50 is guessing). The useful output is the joined data, a working review process, and a list of what to collect next.

## 1. The problem

Support teams usually learn that a customer is unhappy when the cancellation request arrives.

**Question:** do a customer's profile and product usage reveal a cancellation or refund request before it is made?

The target is a *request*, not confirmed churn. The data does not say who actually left.

## 2. The data

The datathon supplied three files:

| File | Rows | Content |
|---|---:|---|
| `customer_support_tickets.csv` | 8,469 | Ticket type, status, channel, satisfaction |
| `customers.csv` | 8,320 | Industry, region, company size, plan |
| `product_usage.csv` | 42,210 | Monthly sessions, active days and actions per product |

Cancellation and refund requests make up 40.7% of tickets.

## 3. Data cleaning

- **Joining:** tickets have no customer ID, so they are matched by email, which is unique per customer.
- **Usage:** monthly rows are summarised to one row per customer and product before joining. Joining them directly would have multiplied tickets.
- **Impossible times:** 1,365 tickets were "resolved" before the first response. Their durations are marked invalid, not made positive.
- **Privacy:** names and emails are left out of the dashboard file.

## 4. Data validation

`pipeline.py` stops if a required column is missing or a customer or ticket ID repeats, and enforces the expected relationship on every join. All ticket emails and usage records match a customer, and the joined table still has 8,469 tickets. Results are saved to `outputs/data_quality_report.json`.

Satisfaction score, resolution time and ticket type are not model inputs, because they are only known once the ticket has been handled.

## 5. Modelling

Customers are kept entirely in training or testing, so the model cannot recognise someone it has already seen.

| Model | ROC-AUC, held-out customers | ROC-AUC, 5-fold mean ± SD | Accuracy |
|---|---:|---:|---:|
| Logistic Regression | 0.514 | 0.506 ± 0.016 | 50.1% |
| Random Forest | 0.496 | 0.488 ± 0.006 | 54.0% |
| Always predict "no request" | 0.500 | 0.500 | 58.5% |

**What this means**

- Neither model beats a simple guess, and cross-validation confirms it was not an unlucky split.
- The scores should not decide how any customer is treated.
- Better inputs are needed before better models: ticket text, renewal dates, earlier tickets, contract value and actual cancellations.

## 6. The final product

A Streamlit dashboard that shows how a support team would work with a review queue once the data supports one. It has an executive overview, a filterable ticket list with observed usage signals and suggested actions, and a page on model limits. Tiers rank tickets for review; they are not probabilities.

## Run it

```bash
pip install -r requirements.txt
python pipeline.py --data-dir data --output-dir outputs
streamlit run app.py
python -m pytest            # needs: pip install pytest
```

GitHub Actions rebuilds the outputs and runs the tests on every push.

```text
data/           datathon files
pipeline.py     validation, joins, features, models, scoring
app.py          dashboard
outputs/        quality report, metrics, scored tickets
tests/          join, leakage and dashboard tests
```

**Author:** Agnes Jeni Makay · [LinkedIn](https://www.linkedin.com/in/agnes-makay) · [Portfolio](https://nesaugust.github.io/)
