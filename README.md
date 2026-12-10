cd ~/ai-journey/airsense

cat > README.md << 'EOF'
# 🌫️ AirSense Hyderabad

**Can machine learning beat "tomorrow will be like today" at forecasting Hyderabad's air pollution?**

I built a next-day PM2.5 forecaster for Hyderabad, tested it honestly on a year the models never saw, and explained its predictions with SHAP.

**Short answer:** the simple rule is very hard to beat. My best model matched it (MAE 5.30 vs 5.33) but did not clearly win. This README shows exactly how I tested that, and why I trust the result.

![App demo](reports/figures/app_demo.png)

---

## 🎯 Goal

Predict tomorrow's average PM2.5 for Hyderabad more accurately than simply assuming tomorrow = today, and explain each forecast.

Useful for: parents of kids with asthma, runners, cyclists, anyone deciding whether to wear a mask.

---

## 📊 Results

Test period: **2020 (182 days), never seen during training or tuning.**

| Model | MAE | RMSE | MAE vs persistence |
|---|---|---|---|
| Persistence (tomorrow = today) | 5.33 | 7.16 | - |
| 7-day average | 8.25 | 10.78 | -54.8% |
| Ridge regression | 7.12 | 9.00 | -33.6% |
| Random Forest | 6.17 | 7.86 | -15.8% |
| LightGBM (basic) | 6.02 | 7.84 | -12.9% |
| **LightGBM (predicts change from today)** | **5.30** | **7.18** | **+0.6%** |

- MAE = average error in PM2.5 points. Lower is better.
- AQI-category accuracy (India CPCB bands): **80.8%** for both the final model and persistence.
- On the 2019 validation year, the final model scored MAE 5.40 vs 5.64 for persistence (4.3% better). On the 2020 test set the gain shrank to 0.6%, which is within noise for 182 days.

### Honest takeaway
Today's PM2.5 already explains most of tomorrow's (correlation 0.58). Tree models trained directly on PM2.5 were clearly worse than the baseline. The only model that caught up was the one that **predicts the change from today** instead of the raw value, trained on 2017+ data with an L1 loss. I tried 3 variants and picked the best on validation, so part of its validation gain was selection luck. That is why the test result matters more.

---

## 🔍 What the data showed (EDA)

![PM2.5 over time](reports/figures/pm25_timeline.png)

- **2,006 daily rows** from 2015-01-04 to 2020-07-01; PM2.5 missing on 115 days (~6%)
- **Seasonality is strong:** winter (Dec-Feb) is dirtiest (~60-70), monsoon (Jun-Aug) cleanest (~20)
- **No weekday/weekend difference**
- **Weak Diwali effect** in Hyderabad (visible in 2015 and 2018 only)
- **Autocorrelation:** today vs tomorrow = 0.58, today vs 7 days ago = 0.26
- **Extreme spikes (500+) in 2015-16** look like outliers or sensor glitches
- **Lockdown:** mean PM2.5 fell from 44.7 (Jan-Mar 2020) to 26.3 (Apr-Jun 2020), but the monsoon also lowers pollution, so this is not a clean lockdown effect

![PM2.5 by month](reports/figures/pm25_by_month.png)

---

## 🛠️ How it works

**Data**
- Pollution: Kaggle *Air Quality Data in India (2015-2020)* by rohanrao, file `city_day.csv`, Hyderabad rows only
- Weather: Open-Meteo historical API (daily temperature, rainfall, max wind speed)

**Features (20)**
- Today's pollutants (PM10, NO2, CO, SO2, O3)
- Weather (temperature, rain, wind)
- PM2.5 today, plus lags of 1, 2, 3 and 7 days
- Rolling 3-day and 7-day mean, rolling 7-day standard deviation
- Calendar: month, weekday, weekend flag, near-Diwali flag

**Target:** tomorrow's PM2.5, shifted onto today's row.

**Final model:** LightGBM (300 trees, 7 leaves, learning rate 0.03, L1 loss) trained on 2017-2018 to predict the *change* from today's PM2.5. The forecast = today + predicted change.

---

## ✅ Why you can trust the numbers

- **Time-based split, no shuffling:** train 2015-2018 (1,341 days), validate 2019 (365), test 2020 (182)
- **No leakage:** every feature is known by the end of the prediction day. Tomorrow's weather is never used, because in real life you'd only have a forecast.
- **Baselines first:** persistence and 7-day average
- **All models reported**, including the ones that lost
- **Test set opened once**, after model choices were made on validation

---

## 🧠 What the model learned (SHAP)

![SHAP](reports/figures/shap_beeswarm.png)

The final model predicts the change from today, so dots to the right push tomorrow's forecast up.

- **Very high PM2.5 today or yesterday** pushes the forecast down: dirty days tend to fall back toward normal
- **Higher temperature, rain and wind** push the forecast down, as physics suggests
- **A very jumpy last week** (high rolling std) pushes the forecast up

---

## ⚠️ Error analysis

- Errors are largest in **January (MAE 8.9)**, when winter pollution jumps suddenly. Past PM2.5 alone can't predict those jumps.
- Worst days in 2020: 9 Jan, 14 Jan, 5 Mar
- Before lockdown the model was slightly worse than persistence (MAE 7.06 vs 6.82); during lockdown slightly better (3.80 vs 4.06). Both gaps are small, so I make no distribution-shift claim.

---

## 🚧 Limitations

- One city-level series, and the data ends in mid-2020
- Small test set (182 days): differences under ~0.3 MAE are noise
- Several model variants were tried on one validation year, so the validation gain is optimistic
- The demo replays 2020 test days; it is not a live forecast
- No forward-looking weather forecast is used

## 🔭 What I would do next

- Add a weather *forecast* feature (as available the day before)
- Cross-validate with `TimeSeriesSplit` instead of a single validation year
- Pull live data daily and track predicted vs actual
- Serve the model through FastAPI + Docker

---

## ▶️ Run it

```bash
git clone https://github.com/Sindhu0012/airsense-hyderabad.git
cd airsense-hyderabad
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python app/app.py
```

Then open http://127.0.0.1:7860 and pick a 2020 date.

To rerun the notebooks, download `city_day.csv` from Kaggle into a `data/` folder. In `notebooks/02_features.ipynb`, set `BASE` to your project folder path.

## 📁 Project structure

```
airsense/
├── notebooks/
│   ├── 01_eda.ipynb          # exploration and findings
│   └── 02_features.ipynb     # weather, features, models, test, SHAP
├── app/
│   ├── app.py                # Gradio demo
│   └── demo_data.csv         # 2020 test days used by the demo
├── models/airsense_lgbm.joblib
├── reports/figures/          # charts used in this README
├── requirements.txt
└── README.md
```

## 🧰 Tech

Python, pandas, NumPy, scikit-learn, LightGBM, SHAP, matplotlib, seaborn, Gradio

---
Built by [Sindhu](https://github.com/Sindhu0012) · [LinkedIn](https://linkedin.com/in/adepu-sindhu-sree-88bb44331)
EOF

head -5 README.md
