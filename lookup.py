import pandas as pd
import json

df = pd.read_csv("data/yield_df.csv")
df = df.drop(columns=["Unnamed: 0"])
df.columns = [c.strip().replace(" ", "_") for c in df.columns]

# Year-specific lookup
year_lookup = {}
for _, row in df.iterrows():
    key = f"{row['Area']}||{row['Item']}||{int(row['Year'])}"
    year_lookup[key] = {
        "rainfall": round(float(row["average_rain_fall_mm_per_year"]), 1),
        "temp": round(float(row["avg_temp"]), 1)
    }

# Historical average fallback
avg_lookup = df.groupby(["Area", "Item"]).agg(
    avg_rainfall=("average_rain_fall_mm_per_year", "mean"),
    avg_temp=("avg_temp", "mean")
).reset_index()

avg_dict = {}
for _, row in avg_lookup.iterrows():
    key = f"{row['Area']}||{row['Item']}"
    avg_dict[key] = {
        "rainfall": round(row["avg_rainfall"], 1),
        "temp": round(row["avg_temp"], 1)
    }

with open("season_lookup_year.json", "w") as f:
    json.dump(year_lookup, f)

with open("season_lookup_avg.json", "w") as f:
    json.dump(avg_dict, f)

print("Year-specific entries:", len(year_lookup))
print("Average fallback entries:", len(avg_dict))