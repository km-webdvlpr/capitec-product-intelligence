# Capitec: Consumer Fintech Ecosystem Adoption Intelligence

Portfolio-grade product analytics case study built on realistic synthetic Capitec-shaped consumer banking data.

## Problem statement
Capitec is not only a transacting bank. It is a consumer fintech ecosystem. The real product question is how users move from basic banking activity into trusted, retained, multi-product use, and where friction breaks that path.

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
- 65.8% of modeled users stay digitally active over 90 days.
- 65.4% behave like primary-banked customers in the quarter.
- 14.8% reach deep ecosystem status.
- Deep users retain 42.4 percentage points better than core-only users.
- Repeated failure months raise next-month churn by 10.1 percentage points versus clean transaction months.
- `value_services` is the easiest non-core attach among primary-banked users at 54.8%.

## Business recommendations
- Convert digitally active but shallow users into deeper product users.
- Treat repeated payment failure as a trust and retention issue, not only a support issue.
- Use the easiest attach products as deliberate ecosystem growth paths.
- Track product depth as a practical signal of durable customer value.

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
