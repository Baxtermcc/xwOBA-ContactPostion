#%%

import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.cm import ScalarMappable
from matplotlib.colors import Normalize
from matplotlib.lines import Line2D
from matplotlib.patches import Polygon

uconn_baseball = pd.read_csv("UConn_full_2026_fall.csv", dtype={
        "Notes": "string",
        "AwayTeamForeignID": "string"
    })
uconn_baseball = uconn_baseball.copy()

ab_results = ["Single", "Double", "Triple", "HomeRun", "Out", "Error", "FieldersChoice"]

uconn_baseball["AB"] = (
    (uconn_baseball["KorBB"] == "Strikeout") |
    (uconn_baseball["PlayResult"].isin(ab_results))
    ).astype(int)

uconn_baseball["AB_total"] = uconn_baseball.groupby("Batter")["AB"].transform("sum")

batted_balls = uconn_baseball[[
    "Batter",
    "BatterSide",
    "TaggedPitchType",
    "TaggedHitType",
    "PlayResult",
    "ContactPositionX",
    "ContactPositionY",
    "ContactPositionZ",
    "ExitSpeed",
    "Bearing",
    "Distance",
    "Angle",
    "AB_total"
]].copy()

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
batted_balls['Up_The_Middle'] = (batted_balls["Direction"] == "Center").astype(int)
batted_balls['Oppo'] = (batted_balls["Direction"] == "Opposite").astype(int)

batted_balls = batted_balls[batted_balls["Direction"] != "Foul"].copy()

batted_balls['Pull%'] = (   
    batted_balls.groupby("Batter")["Pull"].transform('sum') /
    batted_balls.groupby("Batter")["Pull"].transform('count')
) * 100

batted_balls["Air"] = (
    (batted_balls["Angle"] >= 10) & (batted_balls["Angle"] <= 50)).astype(int)

batted_balls["Pull_Air"] = (
    (batted_balls["Direction"] == "Pull") &
    (batted_balls["Air"] == 1)
)

batted_balls["Pull_Air%"] = (
    round((batted_balls.groupby("Batter")["Pull_Air"].transform("sum")) /
    (batted_balls.groupby("Batter")["Pull_Air"].transform("count")) * 100, 4)
)

hitter = "Rispoli, Rob"

pull_air_by_hitter = batted_balls.groupby("Batter")["Pull_Air%"].first()
print(f"{hitter}: {pull_air_by_hitter.loc[hitter]:.1f}%")

# Average Contact Position on both X,Y,Z
batted_balls["avg_ContactPositionX"] = batted_balls.groupby("Batter")["ContactPositionX"].transform("mean")
batted_balls["avg_ContactPositionY"] = batted_balls.groupby("Batter")["ContactPositionY"].transform("mean")
batted_balls["avg_ContactPositionZ"] = batted_balls.groupby("Batter")["ContactPositionZ"].transform("mean")

# Distance from Contact Position on both X,Y,Z
batted_balls["Distance_from_avg_ContactPositionX"] = (
    batted_balls["avg_ContactPositionX"]
    - batted_balls["ContactPositionX"]
)

batted_balls["Distance_from_avg_ContactPositionY"] = (
    batted_balls["avg_ContactPositionY"]
    - batted_balls["ContactPositionY"]
)

batted_balls["Distance_from_avg_ContactPositionZ"] = (
    batted_balls["avg_ContactPositionZ"]
    - batted_balls["ContactPositionZ"]
)

top_hitters = (batted_balls[["Batter", "AB_total"]]
      .drop_duplicates(subset = "Batter")
      .sort_values("AB_total", ascending = False).head(10))

batted_balls_topsix = batted_balls.loc[batted_balls["AB_total"] >= 48]

batted_balls_bd = (batted_balls[batted_balls["Batter"] == "Detwiler, Bryce"])
batted_balls_vl = (batted_balls[batted_balls["Batter"] == "Lombardo, Vincent"])
batted_balls_rr = (batted_balls[batted_balls["Batter"] == "Rispoli, Rob"])
batted_balls_gs = (batted_balls[batted_balls["Batter"] == "Slauson, George"])
batted_balls_em = (batted_balls[batted_balls["Batter"] == "Menzel, Evan"])
batted_balls_cr = (batted_balls[batted_balls["Batter"] == "Righi, Camden"])

hitters = {
    "Bryce Detwiler": batted_balls_bd,
    "Vincent Lombardo": batted_balls_vl,
    "Rob Rispoli": batted_balls_rr,
    "George Slauson": batted_balls_gs,
    "Evan Menzel": batted_balls_em,
    "Camden Righi": batted_balls_cr,
}

fig, ax = plt.subplots(2, 3 ,figsize = (15,9), sharey = True, sharex = True, layout = "constrained")

half_width = 8.5 / 12  # Feet
plate_depth = 17 / 12  # Feet

home_plate_coords = [
    (0.0, 0.0),
    (half_width, -half_width),
    (plate_depth, -half_width),
    (plate_depth, half_width),
    (half_width, half_width),
]

batted_ball_hitters = [
    (ax[0, 0], "Bryce Detwiler (R)", batted_balls_bd),
    (ax[0, 1], "Vincent Lombardo (R)", batted_balls_vl),
    (ax[0, 2], "Rob Rispoli (R)", batted_balls_rr),
    (ax[1, 0], "George Slauson (L)" , batted_balls_gs),
    (ax[1, 1], "Evan Menzel (L)", batted_balls_em),
    (ax[1, 2], "Camden Righi (L)", batted_balls_cr),
]

markers = {"Pull": "o", "Center": "s", "Opposite": "^"}
required_columns = {"ContactPositionX", "ContactPositionZ", "ExitSpeed"}

panels = []
for axis, name, hitter in batted_ball_hitters:
    points = hitter.dropna(subset = required_columns)
    points = points[points["Direction"].isin(markers)]
    panels.append((axis, name, points))
    
    
exit_speeds = pd.concat([points["ExitSpeed"] for _, _, points in panels])
norm = Normalize(vmin= exit_speeds.min(), vmax = exit_speeds.max())
cmap = "viridis"

for axis, name, points in panels:
    hp_polygon = Polygon(home_plate_coords, facecolor = "none", closed = True, 
                edgecolor = "black", linewidth = 2, zorder = 1)
    axis.add_patch(hp_polygon)
    
    for direction, group in points.groupby("Direction"):
        axis.scatter(
            group["ContactPositionX"],
            group["ContactPositionZ"],
            c=group["ExitSpeed"],
            cmap = cmap,
            norm = norm,
            marker = markers[direction],
            s = 35,
            zorder = 2
        )
    
    axis.set_title(f"{name} (n={len(points)})")
    axis.set_aspect("equal", adjustable = "box")
    
fig.colorbar(
    ScalarMappable(norm = norm, cmap = cmap),
    ax = ax.ravel(),
    label = "Exit Velocity (mph)"
)

direction_handles = [
    Line2D([], [], marker=shape, color="gray", linestyle="none", label=direction)
    for direction, shape in markers.items()
]
ax[0,0].legend(handles=direction_handles, title="Hit Direction")

fig.supxlabel("Contact Position X")
fig.supylabel("Contact Position Z")

print(batted_ball_hitters[0][2].columns.tolist())


fig, ax = plt.subplots(figsize = (15,9), layout = "constrained")

for result, group in batted_balls.groupby("PlayResult"):
    ax.scatter(
    group["ExitSpeed"], group["Angle"], 
    label = result, alpha = 0.5
    )

ax.set_xlabel("Exit Speed (mph)")
ax.set_ylabel("Launch Angle (deg)")
ax.legend(title="Play Result")
plt.show()

#############################################
            #assumptions
            
trackman_names = {
    "Bryce Detwiler (R)": "Detwiler, Bryce",
    "Vincent Lombardo (R)": "Lombardo, Vincent",
    "Rob Rispoli (R)": "Rispoli, Rob",
    "George Slauson (L)": "Slauson, George",
    "Evan Menzel (L)": "Menzel, Evan",
    "Camden Righi (L)": "Righi, Camden",
}

eligible = uconn_baseball.loc[
    uconn_baseball["PitchCall"].eq("InPlay")
    & uconn_baseball["PlayResult"].isin(ab_results + ["Sacrifice"])
]
eligible_counts = eligible.groupby("Batter").size()

counts = {}

for axis, display_name, points in panels:
    trackman_name = trackman_names[display_name]
    is_eligible = points.index.isin(eligible.index)
    counts[trackman_name] = is_eligible.sum()
retained_counts = pd.Series(counts)

coverage = pd.DataFrame({
    "eligible": eligible_counts.reindex(retained_counts.index, fill_value = 0),
    "retained": retained_counts,
})

coverage["retained_pct"] = (
    100 * coverage["retained"] / coverage["eligible"].where(coverage["eligible"] > 0)
)
print(coverage.round(1).head(10))

#with pd.option_context('display.max_rows', None, 'display.max_columns', None):
#print(
#    batted_balls.groupby(["Batter", "TaggedPitchType"]).agg(
#        Batted_Balls=("Batter", "size"),
#        Avg_ContactX=("ContactPositionX", "mean"),
#        Avg_DeviationX=("Distance_from_avg_ContactPositionX", "mean"),
#        Pull_Pct = ("Pull", "mean"),
#        Center_Pct = ("Up_The_Middle", "mean"),
#        Oppo_Pct = ("Oppo", "mean"),
#        )
#    )

#batted_balls.jm = batted_balls[batted_balls["Batter"] == ""]

#uconn_baseball_wiwh_JM = batted_balls[
#    batted_balls["Batter"] == "Marshall, Jackson"
#].copy()

#uconn_baseball_wiwh_JM["Distance_from_avg_ContactPositionX"] = (uconn_baseball_wiwh_JM["avg_ContactPositionX"] - uconn_baseball_wiwh_JM["ContactPositionX"])
#uconn_baseball_wiwh_JM["Distance_from_avg_ContactPositionY"] = (uconn_baseball_wiwh_JM["avg_ContactPositionY"] - uconn_baseball_wiwh_JM["ContactPositionY"])
#uconn_baseball_wiwh_JM["Distance_from_avg_ContactPositionZ"] = (uconn_baseball_wiwh_JM["avg_ContactPositionZ"] - uconn_baseball_wiwh_JM["ContactPositionZ"])

#print(uconn_baseball_wiwh_JM[["Batter", "avg_ContactPositionX","Distance_from_avg_ContactPositionX", "Distance_from_avg_ContactPositionY", "Distance_from_avg_ContactPositionZ", "TaggedHitType"]].dropna())
