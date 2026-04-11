# Capitec: Consumer Fintech Ecosystem Adoption Intelligence

Portfolio-grade product analytics case study built on realistic synthetic Capitec-shaped consumer banking data.

## Problem statement
Capitec is not only an account-growth story. The more useful product question is how users move from basic banking activity into deeper product use, and where repeated failure starts to weaken that path.

## Workflow
1. Create a synthetic user base with different banking, digital, and risk profiles
2. Simulate monthly activity across logins, transactions, support contact, and product adoption
3. Measure activation, product depth, retention, and trust friction
4. Turn the signals into product and business decisions

## KPI tree
- Activation: digitally active rate, primary-banked rate
- Adoption depth: 2+ product rate, deep ecosystem rate, attach rates by product
- Retention: 30-day retention, 90-day retention, retention by product depth
- Trust friction: failed transaction exposure, support-contact rate, next-month churn gap

## Dataset explanation
The project generates six linked synthetic datasets:

- `data/users.csv`: customer profile, income, tenure, base segment, and product state
- `data/logins.csv`: login attempts, channels, success flags, and access failures
- `data/transactions.csv`: transaction type, amount, success or failure, and failure reason
- `data/product_usage.csv`: product adoption state and active usage windows
- `data/balances.csv`: monthly transaction balance, savings balance, and credit exposure
- `data/support_events.csv`: support reasons, channels, repeat contact, and resolution time

## Key insights
- 65.3% of modeled users stay digitally active over 90 days.
- 65.6% behave like primary-banked customers in the quarter.
- 13.6% reach deep ecosystem status within the digitally active, primary-banked ladder.
- Deep users retain 41.6 percentage points better than core-only users.
- Repeated failure months raise next-month churn by 9.0 percentage points versus clean transaction months.
- `value_services` is the easiest non-core attach among primary-banked users at 54.4%.

## Business recommendations
- Move digitally active but shallow users into a second product before pushing broader cross-sell.
- Review repeated payment failure as a product-health and retention issue, not only a support issue.
- Use savings and value-services as the first attach paths because they are the easiest additions in this model.
- Track deeper product adoption as a watchpoint for whether value is becoming more durable.

## Project structure
```text
capitec-product-intelligence/
|-- data/
|-- docs/
|-- notebooks/
|-- outputs/
|-- build_case_study.py
|-- README.md
|-- requirements.txt
```

## Run locally
```bash
python build_case_study.py
```

This regenerates the datasets, notebook, output CSVs, charts, and the docs summary.
