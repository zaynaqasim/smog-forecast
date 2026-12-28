# Lahore PM2.5 forecast dashboard

Streamlit prototype for the CS 419 project "Weather-Aware PM2.5 Forecasting for Lahore Smog"
(Zayna Qasim, Hamna Shah). It shows 6, 12 and 24 h forecasts from the trained models (seed 0)
on the curated Lahore dataset.

Run locally: `pip install -r requirements.txt` then `streamlit run app.py`.

Models: `imp_resid_refit` = accuracy mode (default), `imp_rt_w1_refit` = alert mode.
