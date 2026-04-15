"""
Deep Learning Explorer — Streamlit GUI
=======================================
A beginner-friendly web app to try all 6 deep learning architectures
with your own inputs and see live results.

Run locally:
    pip install streamlit tensorflow numpy pandas matplotlib scikit-learn
    streamlit run app.py
"""

import streamlit as st
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib
matplotlib.use('Agg')
import warnings, io, base64, time
warnings.filterwarnings('ignore')

# ── Page Config ────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Deep Learning Explorer",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ── Custom CSS ────────────────────────────────────────────────────────────
st.markdown("""
<style>
    .main-title {
        font-size: 2.5rem;
        font-weight: 900;
        background: linear-gradient(90deg, #1a237e, #42a5f5);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        margin-bottom: 0.2rem;
    }
    .subtitle {
        color: #546e7a;
        font-size: 1.1rem;
        margin-bottom: 1.5rem;
    }
    .card {
        background: #f8f9ff;
        border-left: 4px solid #1a237e;
        padding: 1rem;
        border-radius: 0 8px 8px 0;
        margin: 0.5rem 0;
    }
    .result-box {
        background: #e8f5e9;
        border: 1px solid #66bb6a;
        border-radius: 8px;
        padding: 1rem;
        margin: 0.5rem 0;
    }
    .equation {
        background: #1b1b2f;
        color: #00ff88;
        padding: 0.5rem 1rem;
        border-radius: 6px;
        font-family: monospace;
        font-size: 0.95rem;
        margin: 0.3rem 0;
    }
    .stButton>button {
        background: linear-gradient(90deg, #1a237e, #283593);
        color: white;
        border: none;
        border-radius: 8px;
        padding: 0.5rem 2rem;
        font-size: 1rem;
        font-weight: 600;
        transition: all 0.3s;
    }
    .stButton>button:hover {
        background: linear-gradient(90deg, #283593, #3949ab);
        transform: translateY(-1px);
    }
</style>
""", unsafe_allow_html=True)

# ── Header ────────────────────────────────────────────────────────────────
st.markdown('<p class="main-title">🧠 Deep Learning Explorer</p>', unsafe_allow_html=True)
st.markdown('<p class="subtitle">Beginner-Friendly Interactive Demo · NN · CNN · LSTM · BiLSTM · GRU · Genetic Algorithm</p>', unsafe_allow_html=True)
st.divider()

# ── Sidebar ───────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("### 🎯 Select Architecture")
    model_choice = st.radio(
        "Which model do you want to explore?",
        ["🔵 ANN (Neural Network)",
         "🟢 CNN (Convolutional NN)",
         "🟠 RNN (Recurrent NN)",
         "🟣 LSTM",
         "🔴 BiLSTM",
         "🟡 GRU",
         "⚙️ Genetic Algorithm"],
        index=0
    )
    st.divider()
    st.markdown("### 📚 Quick Reference")
    st.markdown("""
    | Model | Best For |
    |-------|----------|
    | ANN | Tabular data |
    | CNN | Images |
    | RNN | Short sequences |
    | LSTM | Long sequences |
    | BiLSTM | NLP context |
    | GRU | Faster LSTM |
    | GA | Optimisation |
    """)
    st.divider()
    st.caption("📄 See the research paper PDF and Colab notebook for full theory and code.")

# ═══════════════════════════════════════════════════════════════════════════
# ANN SECTION
# ═══════════════════════════════════════════════════════════════════════════
if "ANN" in model_choice:
    st.header("🔵 Artificial Neural Network (ANN)")

    col1, col2 = st.columns([1.2, 1])

    with col1:
        st.markdown("### 🧩 What is an ANN?")
        st.markdown("""
        <div class="card">
        An ANN is a chain of mathematical operations inspired by the brain.
        Each <b>neuron</b> computes: <code>output = activation(W·x + b)</code><br><br>
        Stack many neurons and layers → the network learns complex patterns!
        </div>
        """, unsafe_allow_html=True)

        st.markdown("### ⚙️ Configure Your ANN")
        n_hidden = st.slider("Number of hidden neurons", 2, 64, 16)
        n_layers = st.slider("Number of hidden layers", 1, 4, 2)
        activation = st.selectbox("Activation function", ["relu", "tanh", "sigmoid"])
        lr = st.select_slider("Learning rate", options=[0.0001, 0.001, 0.01, 0.1], value=0.01)
        epochs = st.slider("Training epochs", 100, 2000, 500, step=100)

        st.markdown("### 🎲 Custom Input")
        x1 = st.number_input("Feature 1 (x1)", value=0.5, min_value=0.0, max_value=1.0, step=0.1)
        x2 = st.number_input("Feature 2 (x2)", value=0.3, min_value=0.0, max_value=1.0, step=0.1)

    with col2:
        st.markdown("### 📐 Architecture")
        st.markdown(f"""
        ```
        Input Layer:   2 neurons
               ↓
        Hidden ×{n_layers}: {n_hidden} neurons [{activation.upper()}]
               ↓
        Output Layer:  1 neuron [sigmoid]
        ```
        """)

        st.markdown("### 📊 Key Equations")
        st.markdown('<div class="equation">Forward:  z = W·x + b</div>', unsafe_allow_html=True)
        st.markdown(f'<div class="equation">Activate: a = {activation}(z)</div>', unsafe_allow_html=True)
        st.markdown('<div class="equation">Loss:     BCE = -y·log(ŷ) - (1-y)·log(1-ŷ)</div>', unsafe_allow_html=True)
        st.markdown('<div class="equation">Update:   W ← W - η·∂L/∂W</div>', unsafe_allow_html=True)

    if st.button("🚀 Train ANN on XOR Problem"):
        import tensorflow as tf
        from tensorflow import keras

        with st.spinner("Training ANN..."):
            tf.random.set_seed(42)
            np.random.seed(42)

            X = np.array([[0,0],[0,1],[1,0],[1,1]], dtype=np.float32)
            y = np.array([[0],[1],[1],[0]], dtype=np.float32)

            layers_list = [keras.layers.Dense(n_hidden, activation=activation, input_shape=(2,))]
            for _ in range(n_layers - 1):
                layers_list.append(keras.layers.Dense(n_hidden, activation=activation))
            layers_list.append(keras.layers.Dense(1, activation='sigmoid'))

            model = keras.Sequential(layers_list)
            model.compile(optimizer=keras.optimizers.Adam(lr), loss='binary_crossentropy', metrics=['accuracy'])
            history = model.fit(X, y, epochs=epochs, verbose=0, batch_size=4)

            preds = model.predict(X, verbose=0)
            final_acc = history.history['accuracy'][-1]
            custom_pred = model.predict(np.array([[x1, x2]]), verbose=0)[0][0]

        col_r1, col_r2 = st.columns(2)
        with col_r1:
            st.markdown("### ✅ Training Results")
            st.metric("Final Accuracy", f"{final_acc*100:.1f}%")
            st.metric("Final Loss", f"{history.history['loss'][-1]:.4f}")
            st.markdown("**XOR Predictions:**")
            results_df = pd.DataFrame({
                'Input': ['[0,0]','[0,1]','[1,0]','[1,1]'],
                'Expected': [0,1,1,0],
                'Predicted': [f"{p[0]:.3f}" for p in preds]
            })
            st.dataframe(results_df, hide_index=True)
            st.markdown(f"**Your input [{x1}, {x2}] → {custom_pred:.4f}**")

        with col_r2:
            fig, axes = plt.subplots(1, 2, figsize=(10, 4))
            axes[0].plot(history.history['loss'], color='#1a237e', lw=2)
            axes[0].set_title('Training Loss', fontweight='bold')
            axes[0].set_xlabel('Epoch'); axes[0].grid(alpha=0.3)

            axes[1].plot(history.history['accuracy'], color='#4caf50', lw=2)
            axes[1].set_title('Training Accuracy', fontweight='bold')
            axes[1].set_xlabel('Epoch'); axes[1].grid(alpha=0.3)
            plt.tight_layout()
            st.pyplot(fig)
            plt.close()

# ═══════════════════════════════════════════════════════════════════════════
# CNN SECTION
# ═══════════════════════════════════════════════════════════════════════════
elif "CNN" in model_choice:
    st.header("🟢 Convolutional Neural Network (CNN)")

    col1, col2 = st.columns([1.2, 1])
    with col1:
        st.markdown("""
        <div class="card">
        CNNs extract spatial features from images using sliding filters (kernels).
        A <b>3×3 filter</b> scans the entire image, learning to detect edges, shapes, and objects.
        </div>
        """, unsafe_allow_html=True)

        n_filters_1 = st.select_slider("Filters in Conv Block 1", [8,16,32,64], value=32)
        n_filters_2 = st.select_slider("Filters in Conv Block 2", [16,32,64,128], value=64)
        dropout = st.slider("Dropout rate", 0.0, 0.5, 0.25, 0.05)
        epochs_cnn = st.slider("Training epochs", 3, 20, 5)

    with col2:
        st.markdown("### 🏗️ CNN Architecture")
        st.markdown(f"""
        ```
        Input: 32×32×3 (RGB image)
            ↓
        Conv2D({n_filters_1}, 3×3) + ReLU
        BatchNorm + MaxPool(2×2)
        Dropout({dropout})
            ↓
        Conv2D({n_filters_2}, 3×3) + ReLU
        BatchNorm + MaxPool(2×2)
        Dropout({dropout})
            ↓
        Flatten → Dense(512) → Dense(10)
        Output: 10 class probabilities
        ```
        """)

    if st.button("🚀 Train CNN on CIFAR-10"):
        import tensorflow as tf
        from tensorflow import keras
        from tensorflow.keras.layers import Conv2D, MaxPooling2D, Dense, Flatten, Dropout, BatchNormalization

        with st.spinner("Loading CIFAR-10 and training CNN... (this may take 2-3 minutes)"):
            tf.random.set_seed(42)
            CLASS_NAMES = ['airplane','car','bird','cat','deer','dog','frog','horse','ship','truck']
            (X_tr, y_tr), (X_te, y_te) = keras.datasets.cifar10.load_data()
            X_tr = X_tr[:5000].astype('float32') / 255.0
            y_tr = y_tr[:5000]
            X_te = X_te[:1000].astype('float32') / 255.0
            y_te = y_te[:1000]

            model = keras.Sequential([
                Conv2D(n_filters_1, (3,3), activation='relu', padding='same', input_shape=(32,32,3)),
                BatchNormalization(), MaxPooling2D((2,2)), Dropout(dropout),
                Conv2D(n_filters_2, (3,3), activation='relu', padding='same'),
                BatchNormalization(), MaxPooling2D((2,2)), Dropout(dropout),
                Flatten(), Dense(256, activation='relu'), Dropout(0.5),
                Dense(10, activation='softmax')
            ])
            model.compile('adam', 'sparse_categorical_crossentropy', metrics=['accuracy'])
            history = model.fit(X_tr, y_tr, epochs=epochs_cnn, batch_size=64,
                                validation_data=(X_te, y_te), verbose=0)

            _, test_acc = model.evaluate(X_te, y_te, verbose=0)
            y_pred = np.argmax(model.predict(X_te[:10], verbose=0), axis=1)

        st.metric("Test Accuracy", f"{test_acc*100:.1f}%")
        fig, axes = plt.subplots(1, 2, figsize=(12, 4))
        axes[0].plot(history.history['accuracy'], label='Train', color='#1565c0')
        axes[0].plot(history.history['val_accuracy'], label='Val', color='#f57c00')
        axes[0].set_title('CNN Accuracy', fontweight='bold'); axes[0].legend(); axes[0].grid(alpha=0.3)
        axes[1].plot(history.history['loss'], label='Train', color='#1565c0')
        axes[1].plot(history.history['val_loss'], label='Val', color='#f57c00')
        axes[1].set_title('CNN Loss', fontweight='bold'); axes[1].legend(); axes[1].grid(alpha=0.3)
        plt.tight_layout()
        st.pyplot(fig); plt.close()

        st.markdown("**Sample Predictions (green=correct, red=wrong):**")
        fig2, axes2 = plt.subplots(1, 10, figsize=(14, 2))
        for i in range(10):
            axes2[i].imshow(X_te[i]); axes2[i].axis('off')
            color = 'green' if y_pred[i] == y_te[i][0] else 'red'
            axes2[i].set_title(CLASS_NAMES[y_pred[i]], fontsize=7, color=color)
        plt.tight_layout()
        st.pyplot(fig2); plt.close()

# ═══════════════════════════════════════════════════════════════════════════
# RNN SECTION
# ═══════════════════════════════════════════════════════════════════════════
elif "RNN" in model_choice:
    st.header("🟠 Recurrent Neural Network (RNN)")
    st.markdown("""
    <div class="card">
    RNNs maintain a <b>hidden state</b> that acts as memory across time steps.
    Problem: <b>Vanishing gradients</b> — the network forgets long-ago information.
    This is why LSTM and GRU were invented!
    </div>
    """, unsafe_allow_html=True)

    col1, col2 = st.columns(2)
    with col1:
        seq_len = st.slider("Sequence length", 5, 30, 10)
        n_units  = st.slider("RNN hidden units", 16, 128, 32)
        noise    = st.slider("Data noise level", 0.0, 0.5, 0.1)
        n_steps  = st.number_input("Steps to predict", 1, 20, 5)
        epochs_rnn = st.slider("Epochs", 10, 100, 30)

    with col2:
        st.markdown("### 📐 RNN Equations")
        st.markdown('<div class="equation">h_t = tanh(W_hh·h_(t-1) + W_xh·x_t + b)</div>', unsafe_allow_html=True)
        st.markdown('<div class="equation">y_t = W_hy·h_t + b_y</div>', unsafe_allow_html=True)
        st.markdown("""
        **Key Insight:** The same weights W are reused at every time step.
        This lets the network process sequences of any length!
        """)

    if st.button("🚀 Train RNN on Sine Wave"):
        import tensorflow as tf
        from tensorflow import keras

        np.random.seed(42)
        t = np.linspace(0, 50, 500)
        data = np.sin(t) + noise * np.random.randn(500)

        X_r, y_r = [], []
        for i in range(len(data) - seq_len):
            X_r.append(data[i:i+seq_len])
            y_r.append(data[i+seq_len])
        X_r, y_r = np.array(X_r)[..., np.newaxis], np.array(y_r)

        split = int(0.8 * len(X_r))
        model = keras.Sequential([
            keras.layers.SimpleRNN(n_units, input_shape=(seq_len, 1)),
            keras.layers.Dense(1)
        ])
        model.compile('adam', 'mse')
        history = model.fit(X_r[:split], y_r[:split], epochs=epochs_rnn,
                           validation_data=(X_r[split:], y_r[split:]), verbose=0)

        y_pred_r = model.predict(X_r[split:], verbose=0).flatten()

        fig, axes = plt.subplots(1, 2, figsize=(12, 4))
        axes[0].plot(history.history['loss'], color='#e65100', lw=2, label='Train')
        axes[0].plot(history.history['val_loss'], color='#ff8f00', lw=2, label='Val')
        axes[0].set_title('RNN Training Loss', fontweight='bold'); axes[0].legend(); axes[0].grid(alpha=0.3)

        axes[1].plot(y_r[split:split+100], color='#1565c0', lw=2, label='Actual')
        axes[1].plot(y_pred_r[:100], color='#e53935', lw=2, alpha=0.8, label='Predicted')
        axes[1].set_title('RNN Sine Wave Prediction', fontweight='bold')
        axes[1].legend(); axes[1].grid(alpha=0.3)
        plt.tight_layout()
        st.pyplot(fig); plt.close()

        mae_rnn = np.mean(np.abs(y_r[split:] - y_pred_r))
        st.metric("Mean Absolute Error", f"{mae_rnn:.4f}")

# ═══════════════════════════════════════════════════════════════════════════
# LSTM SECTION
# ═══════════════════════════════════════════════════════════════════════════
elif "LSTM" in model_choice and "Bi" not in model_choice:
    st.header("🟣 Long Short-Term Memory (LSTM)")
    st.markdown("""
    <div class="card">
    LSTM solves the vanishing gradient problem with a <b>cell state</b> (long-term memory)
    protected by three gates: <b>Forget</b> (what to erase), <b>Input</b> (what to write),
    and <b>Output</b> (what to read).
    </div>
    """, unsafe_allow_html=True)

    col1, col2 = st.columns(2)
    with col1:
        lstm_units1 = st.slider("LSTM Layer 1 units", 16, 128, 64)
        lstm_units2 = st.slider("LSTM Layer 2 units", 8, 64, 32)
        seq_len_lstm = st.slider("Look-back window (days)", 10, 100, 50)
        epochs_lstm = st.slider("Training epochs", 5, 50, 20)
        noise_lstm = st.slider("Signal noise", 0.0, 2.0, 0.5)
    with col2:
        st.markdown("### 🔑 The 3 LSTM Gates")
        st.markdown('<div class="equation">Forget:  f_t = σ(W_f·[h_(t-1), x_t] + b_f)</div>', unsafe_allow_html=True)
        st.markdown('<div class="equation">Input:   i_t = σ(W_i·[h_(t-1), x_t] + b_i)</div>', unsafe_allow_html=True)
        st.markdown('<div class="equation">Output:  o_t = σ(W_o·[h_(t-1), x_t] + b_o)</div>', unsafe_allow_html=True)
        st.markdown('<div class="equation">Cell:    C_t = f_t⊙C_(t-1) + i_t⊙tanh(W_C·[h_(t-1),x_t])</div>', unsafe_allow_html=True)
        st.markdown('<div class="equation">Hidden:  h_t = o_t ⊙ tanh(C_t)</div>', unsafe_allow_html=True)

    if st.button("🚀 Train LSTM on Time Series"):
        import tensorflow as tf
        from tensorflow import keras

        np.random.seed(42)
        t = np.linspace(0, 100, 1000)
        signal = 50 + 20*np.sin(0.3*t) + 10*np.cos(0.1*t) + noise_lstm*np.random.randn(1000)

        scaler = __import__('sklearn.preprocessing', fromlist=['MinMaxScaler']).MinMaxScaler()
        scaled = scaler.fit_transform(signal.reshape(-1,1))

        X_l, y_l = [], []
        for i in range(len(scaled)-seq_len_lstm):
            X_l.append(scaled[i:i+seq_len_lstm])
            y_l.append(scaled[i+seq_len_lstm])
        X_l, y_l = np.array(X_l), np.array(y_l)
        split = int(0.8*len(X_l))

        model = keras.Sequential([
            keras.layers.LSTM(lstm_units1, return_sequences=True, input_shape=(seq_len_lstm,1)),
            keras.layers.Dropout(0.2),
            keras.layers.LSTM(lstm_units2),
            keras.layers.Dropout(0.2),
            keras.layers.Dense(1)
        ])
        model.compile('adam', 'mse')
        history = model.fit(X_l[:split], y_l[:split], epochs=epochs_lstm, batch_size=32,
                           validation_data=(X_l[split:], y_l[split:]), verbose=0)

        y_pred_l = scaler.inverse_transform(model.predict(X_l[split:], verbose=0))
        y_true_l = scaler.inverse_transform(y_l[split:])
        mae_l = np.mean(np.abs(y_true_l - y_pred_l))

        fig, axes = plt.subplots(1, 2, figsize=(12, 4))
        axes[0].plot(history.history['loss'], color='#4a148c', lw=2, label='Train')
        axes[0].plot(history.history['val_loss'], color='#ab47bc', lw=2, label='Val')
        axes[0].set_title('LSTM Loss', fontweight='bold'); axes[0].legend(); axes[0].grid(alpha=0.3)

        axes[1].plot(y_true_l[:150], color='#1565c0', lw=2, label='Actual')
        axes[1].plot(y_pred_l[:150], color='#e53935', lw=2, alpha=0.8, label='LSTM Forecast')
        axes[1].set_title('LSTM Time-Series Forecast', fontweight='bold')
        axes[1].legend(); axes[1].grid(alpha=0.3)
        plt.tight_layout()
        st.pyplot(fig); plt.close()
        st.metric("Mean Absolute Error", f"{mae_l:.3f}")

# ═══════════════════════════════════════════════════════════════════════════
# BiLSTM SECTION
# ═══════════════════════════════════════════════════════════════════════════
elif "BiLSTM" in model_choice:
    st.header("🔴 Bidirectional LSTM (BiLSTM)")
    st.markdown("""
    <div class="card">
    BiLSTM runs two LSTMs simultaneously: one reads left→right, one reads right←left.
    This gives the model <b>full context</b> — it understands each word based on both
    what came before AND what comes after.
    </div>
    """, unsafe_allow_html=True)

    st.markdown("### 💬 Try Sentiment Analysis")
    user_text = st.text_area(
        "Enter a movie review:",
        value="This movie was absolutely fantastic! The acting was superb and the plot kept me engaged throughout.",
        height=100
    )

    col1, col2 = st.columns(2)
    with col1:
        st.markdown("### 📐 BiLSTM Equation")
        st.markdown('<div class="equation">→h_t = LSTM_fwd(x_t, →h_(t-1))</div>', unsafe_allow_html=True)
        st.markdown('<div class="equation">←h_t = LSTM_bwd(x_t, ←h_(t+1))</div>', unsafe_allow_html=True)
        st.markdown('<div class="equation">h_t = [ →h_t ; ←h_t ]  (concatenate)</div>', unsafe_allow_html=True)

    with col2:
        st.markdown("### 🎯 Use Cases")
        st.markdown("""
        - ✅ Sentiment Analysis
        - ✅ Named Entity Recognition (NER)
        - ✅ Part-of-Speech Tagging
        - ✅ Question Answering
        - ✅ Protein Structure Prediction
        """)

    if st.button("🔍 Analyse Sentiment (Rule-Based Demo)"):
        positive_words = ['great','good','excellent','fantastic','amazing','wonderful','love','best',
                         'superb','brilliant','perfect','enjoyed','outstanding','awesome','incredible',
                         'engaged','kept','interesting']
        negative_words = ['bad','terrible','awful','horrible','worst','hate','boring','dull','poor',
                         'disappointing','waste','stupid','pathetic','rubbish','dreadful']

        words = user_text.lower().split()
        pos_count = sum(1 for w in words if any(pw in w for pw in positive_words))
        neg_count = sum(1 for w in words if any(nw in w for nw in negative_words))
        total = pos_count + neg_count + 1e-9
        sentiment_score = pos_count / total

        st.markdown(f"### Result for: *\"{user_text[:60]}...\"*" if len(user_text) > 60 else f"### Result for: *\"{user_text}\"*")
        col_r1, col_r2, col_r3 = st.columns(3)
        col_r1.metric("Positive Signal", f"{pos_count} words")
        col_r2.metric("Negative Signal", f"{neg_count} words")
        col_r3.metric("Sentiment Score", f"{sentiment_score:.2f}")

        if sentiment_score > 0.6:
            st.success(f"😊 **POSITIVE SENTIMENT** (score: {sentiment_score:.2f}) — BiLSTM would classify this as POSITIVE")
        elif sentiment_score < 0.4:
            st.error(f"😞 **NEGATIVE SENTIMENT** (score: {sentiment_score:.2f}) — BiLSTM would classify this as NEGATIVE")
        else:
            st.warning(f"😐 **NEUTRAL/MIXED SENTIMENT** (score: {sentiment_score:.2f})")

        fig, ax = plt.subplots(figsize=(6, 3))
        bars = ax.bar(['Positive Words', 'Negative Words'], [pos_count, neg_count],
                     color=['#43a047', '#e53935'], edgecolor='white', linewidth=1.5)
        ax.set_title(f'Sentiment Word Analysis\nScore: {sentiment_score:.2f}', fontweight='bold')
        ax.grid(axis='y', alpha=0.3)
        for bar, val in zip(bars, [pos_count, neg_count]):
            ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.1,
                   str(val), ha='center', fontweight='bold')
        plt.tight_layout()
        st.pyplot(fig); plt.close()

# ═══════════════════════════════════════════════════════════════════════════
# GRU SECTION
# ═══════════════════════════════════════════════════════════════════════════
elif "GRU" in model_choice:
    st.header("🟡 Gated Recurrent Unit (GRU)")
    st.markdown("""
    <div class="card">
    GRU (Cho et al., 2014) is a simplified LSTM with <b>2 gates instead of 3</b>.
    The <b>Update Gate</b> decides how much of the past to keep.
    The <b>Reset Gate</b> decides how much of the past to forget.
    Result: Fewer parameters, faster training, comparable performance!
    </div>
    """, unsafe_allow_html=True)

    col1, col2 = st.columns(2)
    with col1:
        gru_units = st.slider("GRU units", 16, 128, 64)
        seq_gru   = st.slider("Sequence length", 10, 50, 20)
        n_gen     = st.number_input("Characters to generate", 50, 500, 200)
        temp      = st.slider("Temperature (creativity)", 0.1, 2.0, 0.7,
                               help="Higher = more creative/random, Lower = more predictable")
        seed_text = st.text_input("Seed text for generation", "deep learning")

    with col2:
        st.markdown("### 📐 GRU Equations")
        st.markdown('<div class="equation">z_t = σ(W_z·[h_(t-1), x_t])  (update gate)</div>', unsafe_allow_html=True)
        st.markdown('<div class="equation">r_t = σ(W_r·[h_(t-1), x_t])  (reset gate)</div>', unsafe_allow_html=True)
        st.markdown('<div class="equation">h̃_t = tanh(W·[r_t⊙h_(t-1), x_t])</div>', unsafe_allow_html=True)
        st.markdown('<div class="equation">h_t = (1-z_t)⊙h_(t-1) + z_t⊙h̃_t</div>', unsafe_allow_html=True)

        st.markdown("### 🆚 LSTM vs GRU")
        comparison = pd.DataFrame({
            'Feature': ['Gates', 'States', 'Parameters', 'Speed', 'Long Sequences'],
            'LSTM': ['3 gates', '2 (h+C)', 'More', 'Slower', 'Slightly better'],
            'GRU': ['2 gates', '1 (h)', 'Fewer', 'Faster', 'Comparable']
        })
        st.dataframe(comparison, hide_index=True)

    if st.button("🚀 Train GRU & Generate Text"):
        import tensorflow as tf
        from tensorflow import keras

        corpus = (
            "deep learning is a powerful approach to artificial intelligence. "
            "neural networks learn patterns from large amounts of data. "
            "gated recurrent units are efficient for sequence modeling tasks. "
            "the update gate controls information flow in each time step. "
            "machine learning models improve with more training data available. "
        ) * 10

        chars = sorted(set(corpus))
        c2i = {c: i for i, c in enumerate(chars)}
        i2c = {i: c for c, i in c2i.items()}
        V = len(chars)

        X_g, y_g = [], []
        for i in range(0, len(corpus) - seq_gru, 2):
            X_g.append([c2i[c] for c in corpus[i:i+seq_gru]])
            y_g.append(c2i[corpus[i+seq_gru]])
        X_g = np.array(X_g); y_g = np.array(y_g)
        X_oh = tf.one_hot(X_g, V)

        with st.spinner("Training GRU..."):
            model = keras.Sequential([
                keras.layers.GRU(gru_units, return_sequences=True, input_shape=(seq_gru, V)),
                keras.layers.Dropout(0.2),
                keras.layers.GRU(gru_units//2),
                keras.layers.Dense(V, activation='softmax')
            ])
            model.compile('adam', 'sparse_categorical_crossentropy')
            history = model.fit(X_oh, y_g, epochs=30, batch_size=64, verbose=0)

        # Generate
        seed = seed_text.lower()
        if len(seed) < seq_gru:
            seed = seed.rjust(seq_gru)
        seed = seed[-seq_gru:]
        generated = seed

        for _ in range(int(n_gen)):
            x = [c2i.get(c, 0) for c in generated[-seq_gru:]]
            x_oh = tf.one_hot([x], V)
            preds = model.predict(x_oh, verbose=0)[0]
            preds = np.log(preds + 1e-10) / temp
            preds = np.exp(preds) / np.sum(np.exp(preds))
            next_idx = np.random.choice(len(preds), p=preds)
            generated += i2c[next_idx]

        st.markdown("### 📝 Generated Text:")
        st.info(generated)

        fig, ax = plt.subplots(figsize=(8, 3))
        ax.plot(history.history['loss'], color='#f9a825', lw=2)
        ax.set_title('GRU Training Loss', fontweight='bold')
        ax.set_xlabel('Epoch'); ax.set_ylabel('Loss'); ax.grid(alpha=0.3)
        plt.tight_layout()
        st.pyplot(fig); plt.close()

# ═══════════════════════════════════════════════════════════════════════════
# GENETIC ALGORITHM SECTION
# ═══════════════════════════════════════════════════════════════════════════
elif "Genetic" in model_choice:
    st.header("⚙️ Genetic Algorithm (GA)")
    st.markdown("""
    <div class="card">
    Genetic Algorithms mimic natural evolution to find optimal solutions.
    Each <b>chromosome</b> = a candidate solution.
    <b>Fitter</b> solutions are more likely to pass their genes to the next generation.
    GA finds good solutions even when gradient descent fails!
    </div>
    """, unsafe_allow_html=True)

    col1, col2 = st.columns(2)
    with col1:
        pop_size  = st.slider("Population size", 10, 100, 20)
        n_gen     = st.slider("Number of generations", 5, 50, 15)
        mut_rate  = st.slider("Mutation rate", 0.01, 0.5, 0.15)
        func_name = st.selectbox("Function to optimise",
                                  ["Rastrigin", "Sphere", "Rosenbrock"])

    with col2:
        st.markdown("### 🔄 GA Steps")
        st.markdown("""
        1. **Initialise** — Create N random solutions
        2. **Evaluate** — Score each solution (fitness)
        3. **Select** — Pick the best as parents
        4. **Crossover** — Combine parent genes
        5. **Mutate** — Randomly change genes
        6. **Replace** — New generation born
        7. **Repeat** until converged!
        """)

    if st.button("🧬 Run Genetic Algorithm"):
        # Define benchmark functions
        def rastrigin(x): return 10*len(x) + sum(xi**2 - 10*np.cos(2*np.pi*xi) for xi in x)
        def sphere(x): return sum(xi**2 for xi in x)
        def rosenbrock(x): return sum(100*(x[i+1]-x[i]**2)**2 + (1-x[i])**2 for i in range(len(x)-1))

        funcs = {'Rastrigin': rastrigin, 'Sphere': sphere, 'Rosenbrock': rosenbrock}
        obj = funcs[func_name]
        DIMS = 5; BOUNDS = (-5.12, 5.12)

        def fitness(chrom): return -obj(chrom)  # Negate because GA maximises

        # Run GA
        pop = [np.random.uniform(*BOUNDS, DIMS).tolist() for _ in range(pop_size)]
        best_hist, avg_hist = [], []

        progress = st.progress(0)
        for g in range(n_gen):
            fits = [fitness(c) for c in pop]
            best_hist.append(-max(fits))
            avg_hist.append(-np.mean(fits))

            # Selection (tournament)
            def tournament():
                idx = np.random.choice(len(pop), 3, replace=False)
                return pop[max(idx, key=lambda i: fits[i])]

            new_pop = [pop[np.argmax(fits)]]  # Elitism
            while len(new_pop) < pop_size:
                p1, p2 = tournament(), tournament()
                pt = np.random.randint(1, DIMS)
                c1 = p1[:pt] + p2[pt:]
                c2 = p2[:pt] + p1[pt:]
                for c in [c1, c2]:
                    if np.random.random() < mut_rate:
                        c[np.random.randint(DIMS)] = np.random.uniform(*BOUNDS)
                    new_pop.append(c)
            pop = new_pop[:pop_size]
            progress.progress((g+1)/n_gen)

        best_solution = pop[np.argmax([fitness(c) for c in pop])]
        best_value = obj(best_solution)

        st.metric(f"Best {func_name} value found", f"{best_value:.4f}")
        st.metric("Best solution", str([f"{x:.3f}" for x in best_solution]))

        fig, axes = plt.subplots(1, 2, figsize=(12, 4))
        axes[0].plot(best_hist, 'o-', color='#e65100', lw=2, label='Best')
        axes[0].plot(avg_hist, 's--', color='#ff8f00', lw=2, label='Average', alpha=0.7)
        axes[0].set_title(f'GA on {func_name} Function', fontweight='bold')
        axes[0].set_xlabel('Generation'); axes[0].set_ylabel('Objective Value (lower=better)')
        axes[0].legend(); axes[0].grid(alpha=0.3)

        # Show population diversity (dimension 1 vs 2)
        axes[1].scatter([c[0] for c in pop], [c[1] for c in pop],
                       alpha=0.6, s=50, color='#e65100')
        axes[1].scatter([best_solution[0]], [best_solution[1]],
                       color='#1a237e', s=200, marker='*', zorder=5, label='Best')
        axes[1].set_title('Final Population (Dims 1 & 2)', fontweight='bold')
        axes[1].set_xlabel('Dimension 1'); axes[1].set_ylabel('Dimension 2')
        axes[1].legend(); axes[1].grid(alpha=0.3)
        plt.tight_layout()
        st.pyplot(fig); plt.close()

# ── Footer ─────────────────────────────────────────────────────────────────
st.divider()
st.markdown("""
<div style='text-align:center; color:#546e7a; font-size:0.9rem;'>
🧠 Deep Learning Explorer · Built with Streamlit + TensorFlow<br>
📄 Research Paper PDF + 📓 Colab Notebook available in the repo<br>
📚 References: Springer · Wiley · IEEE · Nature (see PDF for full citations)
</div>
""", unsafe_allow_html=True)
