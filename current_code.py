import pandas as pd
import numpy as np

DATA_PATH = "/kaggle/input/datasets/rimm19/hacker/Astram event data_anonymized - Astram event data_anonymizedb40ac87.csv"

df = pd.read_csv(DATA_PATH)

print(df.shape)
df.head()
print("\nDataset Shape:")
print(df.shape)

print("\nColumns:")
print(df.columns.tolist())

print("\nData Types:")
print(df.dtypes)
missing = pd.DataFrame({
    "Missing": df.isnull().sum(),
    "Percent": (
        df.isnull().sum() /
        len(df)
    ) * 100
})

missing = missing.sort_values(
    "Percent",
    ascending=False
)

print(missing.head(50))
for col in df.columns:
    print("\n===================")
    print(col)

    try:
        print(
            df[col]
            .nunique()
        )

        print(
            df[col]
            .dropna()
            .unique()[:10]
        )

    except:
        pass
print(df.describe(include="all").T)
import pandas as pd
import numpy as np

datetime_cols = [
    "start_datetime",
    "end_datetime",
    "closed_datetime",
    "resolved_datetime"
]

for col in datetime_cols:
    if col in df.columns:
        df[col] = pd.to_datetime(
            df[col],
            errors="coerce",
            utc=True
        )

df["closure_minutes"] = (
    df["closed_datetime"] -
    df["start_datetime"]
).dt.total_seconds() / 60

df["resolution_minutes"] = (
    df["resolved_datetime"] -
    df["start_datetime"]
).dt.total_seconds() / 60

df["hour"] = df["start_datetime"].dt.hour
df["dayofweek"] = df["start_datetime"].dt.dayofweek

df["is_weekend"] = (
    df["dayofweek"] >= 5
).astype(int)

print(df.shape)

print(df["closure_minutes"].describe())

print(df["resolution_minutes"].describe())
def severity_rule(minutes):

    if pd.isna(minutes):
        return "UNKNOWN"

    if minutes <= 30:
        return "LOW"

    elif minutes <= 120:
        return "MEDIUM"

    elif minutes <= 360:
        return "HIGH"

    else:
        return "CRITICAL"


df["severity_level"] = (
    df["closure_minutes"]
    .apply(severity_rule)
)

print(
    df["severity_level"]
    .value_counts(dropna=False)
)
resource_map = {
    "LOW": {
        "police": 2,
        "barricades": 1
    },

    "MEDIUM": {
        "police": 4,
        "barricades": 2
    },

    "HIGH": {
        "police": 8,
        "barricades": 4
    },

    "CRITICAL": {
        "police": 15,
        "barricades": 8
    }
}

df["recommended_police"] = (
    df["severity_level"]
    .map(
        lambda x:
        resource_map.get(
            x,
            {"police": 0}
        )["police"]
    )
)

df["recommended_barricades"] = (
    df["severity_level"]
    .map(
        lambda x:
        resource_map.get(
            x,
            {"barricades": 0}
        )["barricades"]
    )
)

print(
    df[
        [
            "severity_level",
            "recommended_police",
            "recommended_barricades"
        ]
    ].head()
)
cause_col = None

for col in df.columns:
    if "cause" in col.lower():
        cause_col = col
        break

print("Cause Column:", cause_col)

if cause_col:
    print(
        df[cause_col]
        .value_counts()
        .head(20)
    )
def smart_severity(row):

    priority = str(
        row.get("priority", "")
    ).lower()

    cause = str(
        row.get("event_cause", "")
    ).lower()

    closure = str(
        row.get(
            "requires_road_closure",
            ""
        )
    ).lower()

    minutes = row.get(
        "closure_minutes",
        np.nan
    )

    if pd.notna(minutes):

        if minutes <= 30:
            return "LOW"

        elif minutes <= 120:
            return "MEDIUM"

        elif minutes <= 360:
            return "HIGH"

        else:
            return "CRITICAL"

    if "high" in priority:
        return "HIGH"

    if closure == "true":
        return "HIGH"

    if cause in [
        "accident",
        "tree_fall",
        "water_logging",
        "public_event",
        "vip_movement",
        "protest"
    ]:
        return "HIGH"

    if cause in [
        "construction",
        "congestion",
        "vehicle_breakdown"
    ]:
        return "MEDIUM"

    return "LOW"


df["severity_level_v2"] = (
    df.apply(
        smart_severity,
        axis=1
    )
)

print(
    df["severity_level_v2"]
    .value_counts()
)
root_cause = (
    df["event_cause"]
    .value_counts()
    .reset_index()
)

root_cause.columns = [
    "event_cause",
    "count"
]

print(root_cause.head(15))
dispatch_rules = {
    "vehicle_breakdown": (2,1),
    "pot_holes": (2,2),
    "construction": (4,4),
    "water_logging": (6,4),
    "accident": (8,4),
    "tree_fall": (8,6),
    "public_event": (10,8),
    "vip_movement": (15,10),
    "protest": (15,10)
}

df["dispatch_police"] = (
    df["event_cause"]
    .map(
        lambda x:
        dispatch_rules.get(
            x,
            (2,1)
        )[0]
    )
)

df["dispatch_barricades"] = (
    df["event_cause"]
    .map(
        lambda x:
        dispatch_rules.get(
            x,
            (2,1)
        )[1]
    )
)

print(
    df[
        [
            "event_cause",
            "dispatch_police",
            "dispatch_barricades"
        ]
    ].head(20)
)
for col in df.columns:
    if (
        "police" in col.lower()
        or "station" in col.lower()
        or "zone" in col.lower()
        or "junction" in col.lower()
    ):
        print(col)
gps_cols = []

for col in df.columns:

    if (
        "lat" in col.lower()
        or "lon" in col.lower()
    ):
        gps_cols.append(col)

print(gps_cols)
station_stats = (
    df.groupby("police_station")
    .agg(
        total_events=("event_cause","count"),
        avg_police=("dispatch_police","mean"),
        avg_barricades=("dispatch_barricades","mean")
    )
    .sort_values(
        "total_events",
        ascending=False
    )
)

print(station_stats.head(20))
zone_stats = (
    df.groupby("zone")
    .agg(
        total_events=("event_cause","count")
    )
    .sort_values(
        "total_events",
        ascending=False
    )
)

print(zone_stats.head(20))
junction_stats = (
    df.groupby("junction")
    .agg(
        total_events=("event_cause","count")
    )
    .sort_values(
        "total_events",
        ascending=False
    )
)

print(junction_stats.head(20))
sample = df.iloc[0]

alert = f"""
🚨 TRAFFIC INCIDENT ALERT

Cause: {sample['event_cause']}

Police Station:
{sample['police_station']}

Zone:
{sample['zone']}

Junction:
{sample['junction']}

Severity:
{sample['severity_level_v2']}

Recommended Officers:
{sample['dispatch_police']}

Recommended Barricades:
{sample['dispatch_barricades']}
"""

print(alert)
print(df.columns.tolist())
def impact_score(row):

    score = 0

    severity = str(
        row["severity_level_v2"]
    )

    if severity == "LOW":
        score += 10

    elif severity == "MEDIUM":
        score += 25

    elif severity == "HIGH":
        score += 40

    elif severity == "CRITICAL":
        score += 50

    priority = str(
        row["priority"]
    ).lower()

    if "high" in priority:
        score += 20

    closure = str(
        row["requires_road_closure"]
    ).lower()

    if closure == "true":
        score += 20

    hotspot_count = junction_stats.loc[
        row["junction"],
        "total_events"
    ] if row["junction"] in junction_stats.index else 0

    if hotspot_count > 40:
        score += 20

    elif hotspot_count > 20:
        score += 10

    return min(score,100)

df["impact_score"] = df.apply(
    impact_score,
    axis=1
)

print(
    df["impact_score"]
    .describe()
)
print(
    df[
        [
            "event_cause",
            "severity_level_v2",
            "impact_score",
            "dispatch_police",
            "dispatch_barricades"
        ]
    ].head(20)
)
df.to_csv(
    "/kaggle/working/events_processed.csv",
    index=False
)

print(df.shape)
diversion_rules = {

    "vehicle_breakdown":
        "Temporary Lane Diversion",

    "accident":
        "Immediate Alternate Route",

    "tree_fall":
        "Road Closure + Diversion",

    "construction":
        "Planned Diversion Route",

    "water_logging":
        "Avoid Low-Lying Roads",

    "public_event":
        "Event Traffic Diversion",

    "vip_movement":
        "Priority Route Activation",

    "protest":
        "Emergency Diversion Route",

    "pot_holes":
        "Slow Traffic Advisory"
}

df["diversion_plan"] = (
    df["event_cause"]
    .map(
        lambda x:
        diversion_rules.get(
            x,
            "Monitor Traffic"
        )
    )
)

print(
    df[
        [
            "event_cause",
            "diversion_plan"
        ]
    ].head(20)
)
def generate_action_v2(row):

    return f"""
ROOT CAUSE ANALYSIS

Cause:
{row['event_cause']}

Historical Frequency:
{row['historical_frequency']} Similar Incidents

Traffic Impact Forecast

Expected Clearance:
{row['expected_clearance_minutes']} Minutes

Impact Score:
{row['impact_score']}

Severity:
{row['severity_level_v2']}

Police Station:
{row['police_station']}

Recommended Deployment

Police:
{row['dispatch_police']} Officers

Barricades:
{row['dispatch_barricades']}

Diversion:
{row['diversion_plan']}
"""

df["action_plan_v2"] = (
    df.apply(
        generate_action_v2,
        axis=1
    )
)

print(
    df["action_plan_v2"]
    .iloc[0]
)
dashboard_stats = {
    "Total Events": len(df),

    "High Severity":
    (
        df["severity_level_v2"]
        == "HIGH"
    ).sum(),

    "Critical Events":
    (
        df["severity_level_v2"]
        == "CRITICAL"
    ).sum(),

    "Road Closures":
    (
        df["requires_road_closure"]
        .astype(str)
        .str.lower()
        == "true"
    ).sum(),

    "Police Stations":
    df["police_station"]
    .nunique(),

    "Zones":
    df["zone"]
    .nunique()
}

for k,v in dashboard_stats.items():
    print(k,":",v)
hotspots = (
    df.groupby(
        ["junction"]
    )
    .size()
    .reset_index(name="events")
    .sort_values(
        "events",
        ascending=False
    )
)

print(
    hotspots.head(20)
)
corridors = (
    df.groupby(
        "corridor"
    )
    .size()
    .reset_index(name="events")
    .sort_values(
        "events",
        ascending=False
    )
)

print(
    corridors.head(20)
)
map_df = df[
    [
        "latitude",
        "longitude",
        "event_cause",
        "severity_level_v2",
        "impact_score",
        "police_station",
        "junction"
    ]
].copy()

print(map_df.head())
historical_frequency = (
    df["event_cause"]
    .value_counts()
    .to_dict()
)

df["historical_frequency"] = (
    df["event_cause"]
    .map(historical_frequency)
)

print(
    df[
        [
            "event_cause",
            "historical_frequency"
        ]
    ].head()
)
def forecast_clearance(row):

    cause = str(
        row["event_cause"]
    ).lower()

    if cause == "vehicle_breakdown":
        return 20

    elif cause == "pot_holes":
        return 30

    elif cause == "construction":
        return 180

    elif cause == "water_logging":
        return 90

    elif cause == "accident":
        return 45

    elif cause == "tree_fall":
        return 60

    elif cause == "public_event":
        return 120

    elif cause == "vip_movement":
        return 60

    elif cause == "protest":
        return 180

    return 30


df["expected_clearance_minutes"] = (
    df.apply(
        forecast_clearance,
        axis=1
    )
)

print(
    df[
        [
            "event_cause",
            "expected_clearance_minutes"
        ]
    ].head(20)
)
map_data = df[
    [
        "latitude",
        "longitude",
        "event_cause",
        "impact_score",
        "severity_level_v2",
        "police_station",
        "junction",
        "expected_clearance_minutes"
    ]
].copy()

map_data = map_data.dropna(
    subset=["latitude","longitude"]
)

print(map_data.shape)

map_data.head()
severity_chart = (
    df["severity_level_v2"]
    .value_counts()
    .reset_index()
)

severity_chart.columns = [
    "Severity",
    "Count"
]

print(severity_chart)
cause_chart = (
    df["event_cause"]
    .value_counts()
    .head(10)
    .reset_index()
)

cause_chart.columns = [
    "Cause",
    "Count"
]

print(cause_chart)
map_data.to_csv(
    "/kaggle/working/map_data.csv",
    index=False
)

cause_chart.to_csv(
    "/kaggle/working/cause_chart.csv",
    index=False
)

severity_chart.to_csv(
    "/kaggle/working/severity_chart.csv",
    index=False
)

df.to_csv(
    "/kaggle/working/events_final.csv",
    index=False
)

print("Dashboard files saved")
pip install streamlit plotly folium streamlit-folium
import streamlit as st
import pandas as pd
import plotly.express as px
import folium
from streamlit_folium import st_folium

st.set_page_config(
    page_title="AI Traffic Command Center",
    layout="wide"
)

df = pd.read_csv("events_final.csv")

st.title("🚦 AI Traffic Command Center")
st.markdown("### Event Impact Forecasting & Smart Resource Allocation System")

total_events = len(df)

high_severity = (
    df["severity_level_v2"] == "HIGH"
).sum()

critical_events = (
    df["severity_level_v2"] == "CRITICAL"
).sum()

road_closures = (
    df["requires_road_closure"]
    .astype(str)
    .str.lower()
    .eq("true")
    .sum()
)

col1, col2, col3, col4 = st.columns(4)

col1.metric("Total Events", total_events)
col2.metric("High Severity", high_severity)
col3.metric("Critical Events", critical_events)
col4.metric("Road Closures", road_closures)

st.divider()

c1, c2 = st.columns(2)

with c1:

    st.subheader("Root Cause Analysis")

    cause_chart = (
        df["event_cause"]
        .value_counts()
        .head(10)
        .reset_index()
    )

    cause_chart.columns = [
        "Cause",
        "Count"
    ]

    fig = px.bar(
        cause_chart,
        x="Cause",
        y="Count",
        title="Top Traffic Causes"
    )

    st.plotly_chart(
        fig,
        width="stretch"
    )

with c2:

    st.subheader("Severity Distribution")

    severity_chart = (
        df["severity_level_v2"]
        .value_counts()
        .reset_index()
    )

    severity_chart.columns = [
        "Severity",
        "Count"
    ]

    fig2 = px.pie(
        severity_chart,
        names="Severity",
        values="Count",
        title="Severity Breakdown"
    )

    st.plotly_chart(
        fig2,
        width="stretch"
    )

st.divider()

c1, c2 = st.columns(2)

with c1:

    st.subheader("Top Traffic Hotspots")

    hotspots = (
        df.groupby("junction")
        .size()
        .reset_index(name="events")
        .sort_values(
            "events",
            ascending=False
        )
        .head(10)
    )

    st.dataframe(
        hotspots,
        width="stretch"
    )

with c2:

    st.subheader("Risk Corridor Analysis")

    corridors = (
        df.groupby("corridor")
        .size()
        .reset_index(name="events")
        .sort_values(
            "events",
            ascending=False
        )
        .head(10)
    )

    fig3 = px.bar(
        corridors,
        x="corridor",
        y="events",
        title="Most Affected Corridors"
    )

    st.plotly_chart(
        fig3,
        width="stretch"
    )

st.divider()

st.subheader("🗺️ Incident Intelligence Map")

map_df = df.dropna(
    subset=["latitude", "longitude"]
)

center_lat = map_df["latitude"].mean()
center_lon = map_df["longitude"].mean()

m = folium.Map(
    location=[center_lat, center_lon],
    zoom_start=11
)

for _, row in map_df.head(1000).iterrows():

    severity = str(
        row["severity_level_v2"]
    )

    if severity == "CRITICAL":
        color = "red"
    elif severity == "HIGH":
        color = "orange"
    elif severity == "MEDIUM":
        color = "blue"
    else:
        color = "green"

    popup = f"""
    <b>Cause:</b> {row['event_cause']}<br>
    <b>Severity:</b> {row['severity_level_v2']}<br>
    <b>Impact Score:</b> {row['impact_score']}<br>
    <b>Police Station:</b> {row['police_station']}<br>
    <b>Clearance:</b> {row['expected_clearance_minutes']} mins<br>
    <b>Diversion:</b> {row['diversion_plan']}
    """

    folium.CircleMarker(
        location=[
            row["latitude"],
            row["longitude"]
        ],
        radius=5,
        color=color,
        fill=True,
        popup=popup
    ).add_to(m)

st_folium(
    m,
    width=1200,
    height=600
)

st.divider()

st.subheader("🤖 AI Action Center")

event_options = (
    df["event_cause"]
    .dropna()
    .unique()
)

selected_event = st.selectbox(
    "Select Event Type",
    sorted(event_options)
)

filtered = df[
    df["event_cause"] == selected_event
]

sample = filtered.iloc[0]

st.text_area(
    "AI Recommendation",
    f"""
ROOT CAUSE ANALYSIS

Cause:
{sample['event_cause']}

Historical Frequency:
{sample['historical_frequency']} Similar Incidents

Traffic Impact Forecast

Expected Clearance:
{sample['expected_clearance_minutes']} Minutes

Impact Score:
{sample['impact_score']}

Severity:
{sample['severity_level_v2']}

Police Station:
{sample['police_station']}

Recommended Deployment:
{sample['dispatch_police']} Officers

Barricades:
{sample['dispatch_barricades']}

Diversion:
{sample['diversion_plan']}
""",
    height=400
)

st.divider()

st.subheader("🚨 Smart Traffic Forecast")

st.info(
    f"""
Event Type: {sample['event_cause']}

Expected Clearance Time: {sample['expected_clearance_minutes']} Minutes

Impact Score: {sample['impact_score']}/100

Severity: {sample['severity_level_v2']}

Recommended Diversion: {sample['diversion_plan']}
"""
)

st.divider()

st.subheader("🚀 Future Expansion Roadmap")

st.markdown(
"""
### Version 2
- Google Maps Traffic API
- Weather API Integration
- Live CCTV Monitoring
- Emergency Vehicle Tracking

### Version 3
- AI Signal Optimization
- Dynamic Diversion Routing
- Smart City Integration

### Version 4
- Digital Twin Bengaluru
- Traffic Simulation Engine
- Predictive Event Planning
"""
)