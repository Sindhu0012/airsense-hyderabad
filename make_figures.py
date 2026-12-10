import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

BASE = os.path.expanduser("~/ai-journey/airsense")
os.makedirs(f"{BASE}/reports/figures", exist_ok=True)

df = pd.read_csv(f"{BASE}/data/city_day.csv", parse_dates=["Date"])
hyd = df[df["City"] == "Hyderabad"].sort_values("Date").set_index("Date")

# Chart 1: PM2.5 over time
plt.figure(figsize=(12, 4))
hyd["PM2.5"].plot(title="Hyderabad PM2.5 over time")
plt.ylabel("PM2.5")
plt.savefig(f"{BASE}/reports/figures/pm25_timeline.png", bbox_inches="tight", dpi=150)
plt.close()

# Chart 2: PM2.5 by month
hyd["month"] = hyd.index.month
plt.figure(figsize=(8, 5))
sns.boxplot(x="month", y="PM2.5", data=hyd)
plt.title("PM2.5 by month")
plt.savefig(f"{BASE}/reports/figures/pm25_by_month.png", bbox_inches="tight", dpi=150)
plt.close()

print("done")
