import streamlit as st
import pandas as pd
import plotly.express as px
from sklearn.cluster import KMeans

st.title("Hit Song DNA 🎧")

# 1. Song data: track, artist, danceability, energy, valence
data = [
    ["Blinding Lights", "The Weeknd", 0.514, 0.730, 0.334],
    ["Shape of You", "Ed Sheeran", 0.825, 0.652, 0.931],
    ["As It Was", "Harry Styles", 0.520, 0.731, 0.662],
    ["Flowers", "Miley Cyrus", 0.707, 0.681, 0.646],
    ["Cruel Summer", "Taylor Swift", 0.552, 0.702, 0.564],
    ["Levitating", "Dua Lipa", 0.702, 0.825, 0.915],
    ["Starboy", "The Weeknd", 0.679, 0.587, 0.486],
    ["Stay", "Justin Bieber", 0.591, 0.764, 0.478],
    ["Someone You Loved", "Lewis Capaldi", 0.501, 0.405, 0.446],
    ["Watermelon Sugar", "Harry Styles", 0.548, 0.816, 0.557],
    ["Bad Guy", "Billie Eilish", 0.701, 0.425, 0.562],
    ["Sunflower", "Post Malone", 0.760, 0.479, 0.913],
    ["Anti-Hero", "Taylor Swift", 0.637, 0.643, 0.533],
    ["Calm Down", "Rema", 0.801, 0.806, 0.802],
    ["Last Last", "Burna Boy", 0.795, 0.565, 0.554],
    ["Essence", "Wizkid ft. Tems", 0.831, 0.713, 0.648],
    ["Bohemian Rhapsody", "Queen", 0.414, 0.404, 0.224],
    ["Heat Waves", "Glass Animals", 0.761, 0.525, 0.531],
    ["Sweater Weather", "The Neighbourhood", 0.612, 0.807, 0.398],
    ["Kill Bill", "SZA", 0.644, 0.735, 0.418],
]

df = pd.DataFrame(data, columns=["track", "artist", "danceability", "energy", "valence"])

# 2. Group songs into 3
model = KMeans(n_clusters=3, random_state=42, n_init=10)
df["group"] = model.fit_predict(df[["danceability", "energy", "valence"]])

# Name groups: low=Chill, middle=Balanced, high=Party
centers = pd.DataFrame(model.cluster_centers_)
order = centers.sum(axis=1).sort_values().index.tolist()
names = {order[0]: "🧖Chill", order[1]: "🧘Balanced", order[2]: "🧑‍🩰Party"}
df["mood"] = df["group"].map(names)

# 3. Scatter chart
st.subheader("Energy vs Danceability")
fig = px.scatter(df, x="energy", y="danceability", color="mood", hover_name="track")
st.plotly_chart(fig)

# 4. Small bar chart: songs per mood
st.subheader("Songs Per Mood")
mood_count = df["mood"].value_counts().reset_index()
mood_count.columns = ["mood", "songs"]
fig2 = px.bar(mood_count, x="mood", y="songs", color="mood")
st.plotly_chart(fig2)

st.dataframe(df)

# 5. Test your own song
st.subheader("Find Your Song Mood")
dance = st.slider("Danceability", 0.0, 1.0, 0.6)
energy = st.slider("Energy", 0.0, 1.0, 0.6)
valence = st.slider("Valence (happiness)", 0.0, 1.0, 0.5)

if st.button("🎶 Find Mood"):
    group = model.predict([[dance, energy, valence]])[0]
    st.success(f"Your song mood is: {names[group]}")
    st.progress(float(group))