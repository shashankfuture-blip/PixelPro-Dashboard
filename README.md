# PixelPro — Data Analytics Individual Project

An interactive Streamlit dashboard that validates a fictional SaaS startup (**PixelPro**) using synthetic customer data.

## What it does
- Generates and presents **synthetic** SaaS customer data (600 customers)
- Demonstrates **data cleaning & transformation** on a raw, messy dataset
- Provides **descriptive statistics** and interactive **exploratory data analysis (EDA)**
- Answers the business question: *Should we launch and scale PixelPro, and how do we acquire and retain customers profitably?*

## Business question
Should PixelPro launch and scale — and what does the data say about acquiring and retaining customers profitably?

## Key findings
- Support tickets are strongly linked to churn (churn rises from ~6% to ~54%).
- Low CSAT predicts churn (churned customers average ~3.5 vs ~4.2).
- Referral and Organic Search convert best at the lowest acquisition cost.

## Tech
Built with Python, Streamlit, pandas, and Plotly.

## Run locally
```
pip install -r requirements.txt
streamlit run app.py
```

## Files
- `app.py` — the dashboard
- `pixelpro_clean.csv` — cleaned dataset used for analysis
- `pixelpro_dirty.csv` — raw dataset used to demonstrate cleaning
- `requirements.txt` — dependencies
