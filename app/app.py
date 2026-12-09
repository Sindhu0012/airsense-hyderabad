import os
import joblib
import pandas as pd
import gradio as gr

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
bundle = joblib.load(os.path.join(ROOT, "models", "airsense_lgbm.joblib"))
model, FEATURES = bundle["model"], bundle["features"]
data = pd.read_csv(os.path.join(ROOT, "app", "demo_data.csv"), index_col=0, parse_dates=True)

BINS = [-float("inf"), 30, 60, 90, 120, 250, float("inf")]
LABELS = ["Good", "Satisfactory", "Moderate", "Poor", "Very Poor", "Severe"]

def category(v):
    for hi, lab in zip(BINS[1:], LABELS):
        if v <= hi:
            return lab

def forecast(date_str):
    row = data.loc[[pd.Timestamp(date_str)]]
    today = float(row["pm25_today"].iloc[0])
    change = float(model.predict(row[FEATURES])[0])
    pred = today + change
    actual = float(row["target"].iloc[0])
    return (
        f"### Forecast for the day after {date_str}\n"
        f"- PM2.5 today: **{today:.1f}** ({category(today)})\n"
        f"- Model forecast for tomorrow: **{pred:.1f}** ({category(pred)})\n"
        f"- What really happened: **{actual:.1f}** ({category(actual)})\n"
        f"- Model expects a change of **{change:+.1f}** from today"
    )

dates = [d.strftime("%Y-%m-%d") for d in data.index]
demo = gr.Interface(
    fn=forecast,
    inputs=gr.Dropdown(dates, value=dates[0], label="Pick a day in 2020"),
    outputs=gr.Markdown(),
    title="AirSense Hyderabad",
    description="Predicts tomorrow's PM2.5 for Hyderabad. Demo uses the 2020 test days the model never saw.",
)

if __name__ == "__main__":
    demo.launch()
