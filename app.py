import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report

st.set_page_config(page_title="Movie Success Predictor", page_icon="🎬", layout="wide")

st.markdown("""
<style>
.stApp {background: linear-gradient(135deg, #101827 0%, #1b2436 55%, #241b2f 100%); color: #f4f6fb;}
[data-testid="stSidebar"] {background-color: #111827;}
h1,h2,h3 {color: #f8fafc;}
div[data-testid="stMetric"] {background: rgba(255,255,255,.07); padding: 14px; border-radius: 12px;}
</style>
""", unsafe_allow_html=True)

st.title("🎬 Movie Success Predictor")
st.caption("Machine Learning application | Predicting Flop, Average or Hit")

@st.cache_data
def load_data(uploaded_file):
    if uploaded_file is not None:
        return pd.read_csv(uploaded_file)
    return pd.read_csv("movie_metadata.csv")

@st.cache_resource
def train_model(data):
    required = {"imdb_score"}
    if not required.issubset(data.columns):
        raise ValueError("CSV must contain the 'imdb_score' column.")

    df = data.copy()
    df["imdb_score"] = pd.to_numeric(df["imdb_score"], errors="coerce")
    df = df.dropna(subset=["imdb_score"]).copy()

    # Same class boundaries as the submitted notebook
    df["Classify"] = np.select(
        [df["imdb_score"] <= 3, df["imdb_score"] <= 6],
        ["Flop", "Average"],
        default="Hit"
    )

    # Match the notebook's excluded columns and high-correlation drop
    excluded = ["movie_title", "movie_imdb_link", "plot_keywords",
                "imdb_score", "Classify", "cast_total_facebook_likes"]
    X = df.drop(columns=[c for c in excluded if c in df.columns])
    y = df["Classify"]

    if X.shape[1] == 0:
        raise ValueError("No usable feature columns found in the CSV.")

    numeric_cols = X.select_dtypes(include=np.number).columns.tolist()
    categorical_cols = X.select_dtypes(exclude=np.number).columns.tolist()

    numeric_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="median"))
    ])
    categorical_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore"))
    ])
    preprocessor = ColumnTransformer([
        ("num", numeric_pipe, numeric_cols),
        ("cat", categorical_pipe, categorical_cols)
    ])

    model = Pipeline([
        ("preprocess", preprocessor),
        ("classifier", RandomForestClassifier(
            n_estimators=300, max_depth=20, min_samples_split=2,
            min_samples_leaf=2, max_features="sqrt", random_state=42,
            n_jobs=-1
        ))
    ])

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    model.fit(X_train, y_train)
    preds = model.predict(X_test)
    acc = accuracy_score(y_test, preds)
    return model, X, y, X_test, y_test, preds, acc, numeric_cols, categorical_cols

with st.sidebar:
    st.header("📁 Dataset")
    uploaded = st.file_uploader("Upload movie_metadata.csv", type=["csv"])
    st.caption("If you do not upload a file, place movie_metadata.csv beside app.py.")

try:
    data = load_data(uploaded)
    model, X, y, X_test, y_test, preds, accuracy, numeric_cols, categorical_cols = train_model(data)
except Exception as e:
    st.error(f"Could not load/train the model: {e}")
    st.info("Upload the movie_metadata.csv file used in your notebook. It must include imdb_score.")
    st.stop()

# Main summary
m1, m2, m3 = st.columns(3)
m1.metric("Movies in dataset", f"{len(data):,}")
m2.metric("Model test accuracy", f"{accuracy*100:.2f}%")
m3.metric("Input features", len(X.columns))

tab1, tab2, tab3 = st.tabs(["🔮 Predict Movie", "📊 Dataset Insights", "🧠 Model Performance"])

with tab1:
    st.subheader("Enter movie information")
    st.write("Fill in the available details. The model will estimate the class based on the dataset patterns.")
    with st.form("prediction_form"):
        values = {}
        cols = st.columns(2)
        for i, feature in enumerate(X.columns):
            sample = X[feature].dropna()
            with cols[i % 2]:
                if feature in numeric_cols:
                    default = float(sample.median()) if not sample.empty else 0.0
                    values[feature] = st.number_input(
                        feature.replace("_", " ").title(),
                        value=default,
                        help="Enter a numeric value. Dataset median is prefilled."
                    )
                else:
                    options = sorted(sample.astype(str).unique().tolist())
                    if not options:
                        options = ["Unknown"]
                    values[feature] = st.selectbox(
                        feature.replace("_", " ").title(),
                        options=options
                    )
        submitted = st.form_submit_button("✨ Predict Movie Success", use_container_width=True)

    if submitted:
        row = pd.DataFrame([{c: values[c] for c in X.columns}])
        prediction = model.predict(row)[0]
        st.divider()
        if prediction == "Hit":
            st.success("Prediction: HIT 🎉")
        elif prediction == "Average":
            st.warning("Prediction: AVERAGE")
        else:
            st.error("Prediction: FLOP")
        st.caption("This is a model estimate, not a guarantee of a movie's real-world performance.")

with tab2:
    st.subheader("Dataset overview")
    a, b = st.columns(2)
    with a:
        counts = y.value_counts().reindex(["Hit", "Average", "Flop"]).fillna(0)
        fig, ax = plt.subplots()
        counts.plot(kind="bar", ax=ax)
        ax.set_title("Movie success class distribution")
        ax.set_xlabel("Class")
        ax.set_ylabel("Number of movies")
        st.pyplot(fig)
        plt.close(fig)
    with b:
        if "imdb_score" in data.columns:
            fig, ax = plt.subplots()
            sns.histplot(pd.to_numeric(data["imdb_score"], errors="coerce").dropna(), bins=20, kde=True, ax=ax)
            ax.set_title("IMDb score distribution")
            st.pyplot(fig)
            plt.close(fig)
    st.subheader("Dataset preview")
    st.dataframe(data.head(20), use_container_width=True)

with tab3:
    st.subheader("Random Forest performance")
    st.metric("Test accuracy", f"{accuracy*100:.2f}%")
    labels = ["Average", "Flop", "Hit"]
    cm = confusion_matrix(y_test, preds, labels=labels)
    fig, ax = plt.subplots()
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
                xticklabels=labels, yticklabels=labels, ax=ax)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")
    ax.set_title("Confusion Matrix")
    st.pyplot(fig)
    plt.close(fig)
    st.text("Classification report")
    st.code(classification_report(y_test, preds, zero_division=0))

st.divider()
st.caption("Project: Predicting Movie Success | Classes: Flop (IMDb ≤ 3), Average (3 < IMDb ≤ 6), Hit (IMDb > 6)")
