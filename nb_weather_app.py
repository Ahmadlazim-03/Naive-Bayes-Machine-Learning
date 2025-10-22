import streamlit as st
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.naive_bayes import CategoricalNB
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
import plotly.express as px


@st.cache_data
def load_dataset(path='data/weather_classification_data.csv'):
    return pd.read_csv(path)


def encode_features(X):
    encoders = {}
    X_enc = X.copy()
    for col in X.columns:
        le = LabelEncoder()
        X_enc[col] = le.fit_transform(X[col])
        encoders[col] = le
    return X_enc, encoders


def encode_label(y):
    le = LabelEncoder()
    return le.fit_transform(y), le


def train_model(X, y):
    model = CategoricalNB()
    model.fit(X, y)
    return model


def main():
    st.set_page_config(page_title='Naive Bayes Weather', page_icon='🌤️', layout='wide')

    st.markdown("""
    <style>
    .stApp { background: linear-gradient(180deg, #f8fafc 0%, #ffffff 100%); }
    .title {font-size:32px; font-weight:700; color:#0f172a}
    .subtitle {color:#475569}
    </style>
    """, unsafe_allow_html=True)

    col1, col2 = st.columns([2, 1])
    with col1:
        st.markdown('<div class="title">Naive Bayes Weather Classifier</div>', unsafe_allow_html=True)
        st.markdown('<div class="subtitle">Train a categorical Naive Bayes model and compare with manual calculation</div>', unsafe_allow_html=True)
    with col2:
        st.image('https://images.unsplash.com/photo-1501973801540-537f08ccae7d?w=400&q=80', width=160)

    df = load_dataset()

    st.sidebar.header('Settings')
    csv_files = ['data/weather_classification_data.csv']
    dataset_choice = st.sidebar.selectbox('Dataset', csv_files)

    # Default features and label
    default_features = ['Cloud Cover', 'Season', 'Location']
    label_col = 'Weather Type'

    if st.sidebar.button('Reload dataset'):
        df = load_dataset(dataset_choice)

    st.header('Dataset preview')
    st.dataframe(df.head())

    st.subheader('Choose features (categorical)')
    features = st.multiselect('Features', options=list(df.columns), default=default_features)

    st.subheader('Label column')
    label = st.selectbox('Label', options=list(df.columns), index=list(df.columns).index(label_col) if label_col in df.columns else 0)

    if not features:
        st.warning('Please choose at least one feature')
        st.stop()

    X = df[features]
    y = df[label]

    # Encoding
    X_enc, encs = encode_features(X)
    y_enc, y_enc_obj = encode_label(y)

    st.markdown('---')
    st.subheader('Train / Test split')
    test_size = st.slider('Test set size (%)', 5, 50, 20)
    X_train, X_test, y_train, y_test = train_test_split(X_enc, y_enc, test_size=test_size/100.0, random_state=42)

    st.write(f"Training samples: {len(X_train)} — Test samples: {len(X_test)}")

    # Train
    model = train_model(X_train, y_train)

    # Eval
    y_pred = model.predict(X_test)
    acc = accuracy_score(y_test, y_pred)

    colA, colB, colC = st.columns(3)
    colA.metric('Accuracy', f"{acc*100:.2f}%")
    colB.metric('Classes', str(list(y_enc_obj.classes_)))
    colC.metric('Features', str(features))

    st.subheader('Confusion matrix')
    cm = confusion_matrix(y_test, y_pred)
    cm_df = pd.DataFrame(cm, index=y_enc_obj.classes_, columns=y_enc_obj.classes_)
    fig = px.imshow(cm_df, text_auto=True, aspect='auto', color_continuous_scale='Blues')
    st.plotly_chart(fig, use_container_width=True)

    st.subheader('Classification report')
    st.text(classification_report(y_test, y_pred, target_names=y_enc_obj.classes_))

    st.markdown('---')
    st.subheader('Manual prediction (enter values)')
    manual_inputs = {}
    for f in features:
        vals = sorted(df[f].unique())
        manual_inputs[f] = st.selectbox(f, vals, key=f)

    if st.button('Predict manual input'):
        # encode manual input with stored encoders
        x_manual = {}
        for f in features:
            le = encs[f]
            try:
                x_manual[f] = le.transform([manual_inputs[f]])[0]
            except Exception:
                st.error(f"Value {manual_inputs[f]} not seen in training for feature {f}")
                x_manual[f] = 0

        x_df = pd.DataFrame([x_manual])
        pred_enc = model.predict(x_df)[0]
        pred_label = y_enc_obj.inverse_transform([pred_enc])[0]
        st.success(f"Predicted Weather Type: {pred_label}")

        # show per-class probabilities
        probs = model.predict_proba(x_df)[0]
        prob_df = pd.DataFrame({'class': y_enc_obj.classes_, 'prob': probs})
        st.table(prob_df.sort_values('prob', ascending=False).reset_index(drop=True))

    st.markdown('---')
    st.caption('Model uses sklearn CategoricalNB (with smoothing). To match manual Excel counts exactly, implement same smoothing/encoding in Excel or change model accordingly.')


if __name__ == '__main__':
    main()
