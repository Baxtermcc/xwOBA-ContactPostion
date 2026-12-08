import pandas as pd
import duckdb
import matplotlib.pyplot as plt


rr_batmetrics = pd.read_csv("All_swings_by_player_1791808116493.csv")
cr_batmetrics = pd.read_csv("All_swings_by_player_1791808871042.csv")
ac_batmetrics = pd.read_csv("All_swings_by_player_1791810543885.csv")
ct_batmetrics = pd.read_csv("All_swings_by_player_1791810902659.csv")

for name, df in [("rr", rr_batmetrics), ("cr", cr_batmetrics),
                 ("ac", ac_batmetrics), ("ct", ct_batmetrics)]:
    print(name, df.shape)

all_swings = duckdb.sql("""
    SELECT *, 'rr' AS source FROM rr_batmetrics
    UNION ALL
    SELECT *, 'cr' AS source FROM cr_batmetrics
    UNION ALL
    SELECT *, 'ac' AS source FROM ac_batmetrics
    UNION ALL
    SELECT *, 'ct' AS source FROM ct_batmetrics
""").df()

swings = duckdb.sql("""
    SELECT 
    "Swing Timestamp", 
    first_name, 
    last_name,
    "Bat Speed (MPH)", 
    "Peak Hand Speed (MPH)", 
    "Rotational Acceleration (G's)", 
    "On Plane Efficiency (%)", 
    "Attack Angle (°'s)", 
    "Vert. Bat Angle (°'s)", 
    "Time to Contact (s)",
    source
    FROM all_swings
""").df()

swings.boxplot("Bat Speed (MPH)", by = "source", vert=False)

#Creates a simple box plot with each persons bat speed

fig, ax = plt.subplots(figsize = (10,7))

for name, group in swings.groupby("source"):
    ax.scatter(group["Attack Angle (°'s)"], group["Bat Speed (MPH)"], 
               label = name)
plt.show()


swingspeed_avg = swings.groupby('source').mean(numeric_only = True)

profile = swings.groupby("source").agg(
    swing_count=("Bat Speed (MPH)", "count"),
    mean_batspeed=("Bat Speed (MPH)", "mean"),
    mean_handspeed=("Peak Hand Speed (MPH)", "mean"),
    mean_rotationalaccel=("Rotational Acceleration (G's)", "mean"),
    mean_onplaneeff=("On Plane Efficiency (%)", "mean"),
    mean_attackangle=("Attack Angle (°'s)", "mean"),
    sd_attackangle=("Attack Angle (°'s)", "std"),
    mean_vertbatangle=("Vert. Bat Angle (°'s)", "mean"),
    mean_timetocontact=("Time to Contact (s)", "mean"),
    sd_timetocontact=("Time to Contact (s)", "std"),
)


