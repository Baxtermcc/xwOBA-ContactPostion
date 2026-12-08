import pandas as pd
import matplotlib.pyplot as plt

uconn_baseball = pd.read_csv("UConn_full_2026_fall.csv")
uconn_baseball = uconn_baseball.copy()
#print(uconn_baseball.columns.tolist())

#print(uconn_baseball["KorBB"].unique())
#print(uconn_baseball["PlayResult"].unique())

ab_results = ["Single", "Double", "Triple", "HomeRun", "Out", "Error", "FieldersChoice"]

uconn_baseball["AB"] = (
    (uconn_baseball["KorBB"] == "Strikeout") |
    (uconn_baseball["PlayResult"].isin(ab_results))
    ).astype(int)

uconn_baseball["AB_total"] = uconn_baseball.groupby("Batter")["AB"].transform("sum")

batted_balls = uconn_baseball[[
    "Batter",
    "BatterSide",
    "ExitSpeed",
    "Bearing",
    "Distance",
    "Angle",
    "AB_total"
]]

batted_balls = batted_balls.dropna(subset=["Batter", "Bearing", "Distance", "Angle", "AB_total"])

directions = []

for i in range(len(batted_balls)):
    bearing = batted_balls["Bearing"].iloc[i]
    hand = batted_balls["BatterSide"].iloc[i]

    if bearing < -45 or bearing > 45:
        directions.append("Foul")

    elif bearing >= -15 and bearing <= 15:
        directions.append("Center")
    
    elif hand == "Right":
        if bearing < -15:
            directions.append("Pull")
        else:
            directions.append("Opposite")

    elif hand == "Left":
        if bearing < -15:
            directions.append("Opposite")
        else:
            directions.append("Pull")

    else:
        directions.append("?")

batted_balls["Direction"] = directions

batted_balls['Pull'] = (batted_balls["Direction"] == "Pull").astype(int)

fair_balls = batted_balls[batted_balls["Direction"] != "Foul"].copy()

fair_balls['Pull%'] = (   
    fair_balls.groupby("Batter")["Pull"].transform('sum') /
    fair_balls.groupby("Batter")["Pull"].transform('count')
) * 100

fair_balls["Air"] = (
    (fair_balls["Angle"] >= 10) & (fair_balls["Angle"] <= 50)).astype(int)

fair_balls["Pull_Air"] = (
    (fair_balls["Direction"] == "Pull") &
    (fair_balls["Air"] == 1)
)

fair_balls["Pull_Air%"] = (
    round((fair_balls.groupby("Batter")["Pull_Air"].transform("sum")) /
    (fair_balls.groupby("Batter")["Pull_Air"].transform("count")) * 100, 4)
)

print(fair_balls[["Batter", "Pull%", "Pull_Air%"]].drop_duplicates(subset = "Batter"))

