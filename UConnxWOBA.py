import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
from sklearn.preprocessing import MinMaxScaler
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import confusion_matrix
from sklearn.metrics import classification_report
from sklearn.model_selection import GroupShuffleSplit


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

uconn_baseball["BB"] = (
    (uconn_baseball["KorBB"] == "Walk")
).astype(int)

uconn_baseball["HBP"] = (
    (uconn_baseball["PitchCall"] == "HitByPitch")
).astype(int)

uconn_baseball["SF"] = (
    (uconn_baseball["PlayResult"] == "Sacrifice")
).astype(int)

# print(uconn_baseball.groupby("Batter")[["AB", "BB", "SF", "HBP"]].sum().sum(axis = 1))

#######################################################
                        #wOBA

hit_columns = ["Single", "Double", "Triple", "HomeRun"]
hit_counts = pd.crosstab(
    uconn_baseball["Batter"], uconn_baseball["PlayResult"]
)

batter_stats = uconn_baseball.groupby("Batter")[["AB", "SF", "HBP"]].sum()
batter_stats["BB"] = uconn_baseball["KorBB"].eq("Walk").groupby(uconn_baseball["Batter"]).sum()

batter_stats[hit_columns] = hit_counts.reindex(
    index=batter_stats.index,
    columns=hit_columns,
    fill_value=0,
)

weights = pd.Series({
    "BB": 0.702,
    "HBP": 0.733,
    "Single": 0.897,
    "Double": 1.275,
    "Triple": 1.614,
    "HomeRun": 2.079,
})

batter_stats["wOBA_num"] = (
    batter_stats[weights.index].mul(weights, axis = "columns").sum(axis = 1)
)

denominator = batter_stats[["AB", "BB", "SF", "HBP"]].sum(axis = 1)
batter_stats["wOBA_denom"] = denominator

batter_stats["wOBA"] = batter_stats["wOBA_num"] / denominator

########################################################3
                        #xwOBA

hit_types = ["Single", "Double", "Triple", "HomeRun"]
features = ["ExitSpeed", "Angle"]

is_hit = uconn_baseball["PlayResult"].isin(hit_types)
is_other_contact = (
    uconn_baseball["PlayResult"].isin(["Out", "Error", "FieldersChoice"])
    | uconn_baseball["SF"].eq(1))

batted_balls = (
    uconn_baseball.loc[is_hit | is_other_contact]
    .dropna(subset=features + ["GameID"])
    .reset_index(drop=True)
)

x = batted_balls[features]
y = batted_balls["PlayResult"].where(
    batted_balls["PlayResult"].isin(hit_types), "NoHit"
)

split = GroupShuffleSplit(n_splits= 1, test_size = 0.2, random_state= 11)
train_rows, test_rows = next(split.split(x,y, groups = batted_balls["GameID"]))

x_train = x.iloc[train_rows]
x_test = x.iloc[test_rows]
y_train = y.iloc[train_rows]

scaler = MinMaxScaler()
x_train_scaled = scaler.fit_transform(x_train)
x_test_scaled = scaler.transform(x_test)

knn= KNeighborsClassifier(n_neighbors= 10)
knn.fit(x_train_scaled, y_train)

probabilities = pd.DataFrame(
    knn.predict_proba(x_test_scaled),
    columns=knn.classes_,
    index = x_test.index
)

hit_weights = weights[hit_types]
except_contact_value = (
    probabilities.reindex(columns=hit_types, fill_value = 0)
    .mul(hit_weights, axis = "columns").sum(axis = 1)
)

test_balls = batted_balls.loc[x_test.index, ["Batter", "PlayResult"]].copy()
test_balls["expected_contact_value"] = except_contact_value

test_games = batted_balls.iloc[test_rows]["GameID"].unique()
held_out = uconn_baseball.loc[uconn_baseball["GameID"].isin(test_games)]

scored_balls = test_balls.dropna(subset=["expected_contact_value"]).copy()
scored_balls["actual_contact_value"] = (
    scored_balls["PlayResult"].map(hit_weights).fillna(0)
)

contact_totals = scored_balls.groupby("Batter").agg(
    scored_balls=("expected_contact_value", "size"),
    expected_contact=("expected_contact_value", "sum"),
    actual_contact=("actual_contact_value", "sum"),
)

non_contact_totals = (
    held_out.assign(K=held_out["KorBB"].eq("Strikeout"))
    .groupby("Batter")[["K", "BB", "HBP"]]
    .sum()
)

comparison = contact_totals.join(non_contact_totals, how="outer").fillna(0)
comparison["wOBA_denom"] = comparison[["scored_balls", "K", "BB", "HBP"]].sum(axis=1)
comparison = comparison.loc[comparison["wOBA_denom"] > 0].copy()

walk_hbp_value = 0.702 * comparison["BB"] + 0.733 * comparison["HBP"]

comparison["wOBA_num"] = comparison["actual_contact"] + walk_hbp_value
comparison["xwOBA_num"] = comparison["expected_contact"] + walk_hbp_value
comparison["wOBA"] = comparison["wOBA_num"] / comparison["wOBA_denom"]
comparison["xwOBA"] = comparison["xwOBA_num"] / comparison["wOBA_denom"]

# Keep your contact-only metric in the same table.
contact_count = comparison["scored_balls"]
comparison["xwOBAcon"] = comparison["expected_contact"] / contact_count.where(contact_count > 0)
comparison["wOBAcon"] = comparison["actual_contact"] / contact_count.where(contact_count > 0)

print(comparison[["scored_balls", "wOBA_denom", "wOBA", "wOBAcon", "xwOBA", "xwOBAcon"]].round(3))

########################################################################
                        #Assuptions

calibration = test_balls[["PlayResult", "expected_contact_value"]].copy()

hit_weights = weights[["Single", "Double", "Triple", "HomeRun"]]
calibration["actual_contact_value"] = (
    calibration["PlayResult"].map(hit_weights).fillna(0)
)

calibration = calibration.dropna(subset = ["expected_contact_value"])

calibration["group"] = pd.qcut(
    calibration["expected_contact_value"],
    q=4,
    duplicates="drop"
)

calibration_summary = (
    calibration.groupby("group", observed=True)
    .agg(
        mean_predicted=("expected_contact_value", "mean"),
        mean_actual=("actual_contact_value", "mean"),
        n=("expected_contact_value", "size"),
    )
    .reset_index()
)

fig, ax = plt.subplots(figsize = (7,7), layout = "constrained")

ax.scatter(
    calibration_summary["mean_predicted"],
    calibration_summary["mean_actual"],
    s = 70,
    color = "navy"
)

upper = calibration_summary[["mean_predicted", "mean_actual"]].max().max() + 0.05
ax.plot([0, upper], [0, upper], "--", color = "gray", label = "Actual = predicted")

ax.set_xlim(0, upper)
ax.set_ylim(0, upper)
ax.set_aspect("equal", adjustable="box")
ax.set_xlabel("Mean predicted wOBA on contact")
ax.set_ylabel("Mean actual wOBA on contact")
ax.set_title("xwOBA Calibration on Held-Out Batted Balls")
ax.legend()
plt.show()

print(comparison[["wOBA", "wOBAcon", "xwOBA", "xwOBAcon"]].mean())