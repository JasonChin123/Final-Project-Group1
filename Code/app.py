import ast
import posixpath
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

st.set_page_config(page_title="ECG Classification", layout="wide")

LEADS = ["I", "II", "III", "aVR", "aVL", "aVF", "V1", "V2", "V3", "V4", "V5", "V6"]
CLASSES = {"NORM": "Normal", "MI": "Myocardial infarction", "STTC": "ST/T change",
           "CD": "Conduction disturbance", "HYP": "Hypertrophy"}

# Plain early-2000s page: white background, serif text, blue banner, link-style menu
st.markdown("""
<style>
#MainMenu, footer, header {visibility: hidden;}
.stApp {background: #fff;}
.block-container {max-width: 100%; padding: 0 2rem 1rem 2rem;}
.stApp h1, .stApp h2, .stApp h3, .stApp p, .stApp li, .stApp label, .stApp td, .stApp th,
.stApp [data-testid="stCaptionContainer"], .stApp [data-testid="stMarkdownContainer"] {
    color: #000 !important; font-family: "Times New Roman", Times, serif;}
.banner {background: #003366; color: #fff; padding: 18px 20px; border-bottom: 4px solid #cc0000;
    font-family: Verdana, Arial, sans-serif; font-size: 26px; font-weight: bold;}
.banner small {display: block; font-size: 12px; font-weight: normal; color: #ccd9e6;}
[data-baseweb="tab-list"] {background: #dde6ee; border-bottom: 1px solid #003366; gap: 0;}
button[role="tab"] {font-family: Verdana, Arial, sans-serif; font-size: 13px; padding: 6px 18px;
    border-right: 1px solid #99aabb;}
button[role="tab"] p {color: #0000cc !important; text-decoration: underline;
    font-family: Verdana, Arial, sans-serif; font-size: 13px;}
button[role="tab"][aria-selected="true"] {background: #fff;}
button[role="tab"][aria-selected="true"] p {color: #000 !important; text-decoration: none; font-weight: bold;}
[data-baseweb="tab-highlight"] {display: none;}
table.plain {border-collapse: collapse; width: 100%; font-size: 14px;}
table.plain th {background: #dde6ee; text-align: left;}
table.plain th, table.plain td {border: 1px solid #888; padding: 3px 8px; color: #000;}
</style>
<div class="banner">ECG Classification<small>12-lead ECGs from the PTB-XL dataset</small></div>
""", unsafe_allow_html=True)


def table(df, **kw):
    st.markdown(df.to_html(index=False, classes="plain", border=0, na_rep="-", **kw),
                unsafe_allow_html=True)


tab_bg, tab_ds, tab_data, tab_how, tab_res, tab_why = st.tabs(
    ["Home", "Explore the dataset", "Sample ECGs", "How data goes in", "Results", "Why this ranking"])


# ---------------- Home ----------------
with tab_bg:
    st.header("About this project")
    st.write(
        "An ECG records the electrical activity of the heart from 12 leads. We trained models on "
        "21,430 ten-second recordings to sort each one into five diagnostic groups. "
        "One ECG can have more than one label. Train and test sets follow the dataset's "
        "recommended folds, so no patient appears in both."
    )
    table(pd.DataFrame({"Label": list(CLASSES), "Meaning": list(CLASSES.values())}))


# ---------------- Sample ECGs ----------------
WEB = "https://physionet.org/files/ptb-xl/1.0.1"  # used when the dataset isn't on this computer


def find_data():
    here = Path(__file__).resolve().parent
    for base in (here, here.parent, Path.cwd()):
        for folder in (base, base / "Data"):
            hits = list(folder.glob("ptbxl_database.csv")) + list(folder.glob("ptb-xl*/ptbxl_database.csv"))
            if hits:
                return hits[0].parent
    return None


@st.cache_data(show_spinner="Loading ECG list...")
def load_meta(base):
    meta = pd.read_csv(f"{base}/ptbxl_database.csv", index_col="ecg_id")
    scp = pd.read_csv(f"{base}/scp_statements.csv", index_col=0)
    scp = scp[scp.diagnostic == 1]["diagnostic_class"]
    meta["labels"] = meta.scp_codes.apply(
        lambda s: sorted({scp[c] for c in ast.literal_eval(s) if c in scp.index}))
    return meta


@st.cache_data(show_spinner="Fetching ECG...")
def load_ecg(base, rel):
    import wfdb
    if base == WEB:
        return wfdb.rdsamp(posixpath.basename(rel), pn_dir="ptb-xl/1.0.1/" + posixpath.dirname(rel))[0]
    return wfdb.rdsamp(f"{base}/{rel}")[0]


def synthetic_ecg(seconds=10, fs=100, bpm=70):
    t = np.arange(0, seconds, 1 / fs)
    sig = np.zeros_like(t)
    for beat in np.arange(0.4, seconds, 60 / bpm):
        for c, a, w in [(-0.2, 0.15, 0.04), (-0.03, -0.12, 0.012), (0, 1.0, 0.012),
                        (0.03, -0.25, 0.012), (0.25, 0.3, 0.07)]:
            sig += a * np.exp(-((t - beat - c) ** 2) / (2 * w ** 2))
    noise = np.random.default_rng(0).standard_normal((len(t), 12)) * 0.02
    return sig[:, None] * np.linspace(1, 0.3, 12) + noise


def plot_ecg(x, fs=100, seconds=5):
    x = x[: seconds * fs]
    t = np.arange(len(x)) / fs
    fig, axes = plt.subplots(6, 2, figsize=(12, 4.6), sharex=True)
    for i, ax in enumerate(axes.T.flatten()):
        ax.plot(t, x[:, i], color="black", lw=0.8)
        ax.text(0.005, 0.8, LEADS[i], transform=ax.transAxes, fontsize=8, fontweight="bold")
        ax.set_yticks([]); ax.set_xticks(range(seconds + 1))
        ax.tick_params(labelsize=7, length=2)
        ax.grid(color="#f3c4c4", lw=0.6)
        for s in ax.spines.values():
            s.set_visible(False)
    fig.tight_layout(pad=0.4)
    return fig


# ---------------- Explore the dataset ----------------
with tab_ds:
    st.header("Explore the dataset")
    st.write("The whole dataset is one big list of examples. Let's look at one, then at the list.")

    base_ds = str(find_data() or WEB)
    try:
        meta_ds = load_meta(base_ds)
        meta_ds = meta_ds[meta_ds.labels.str.len() > 0]  # keep ECGs with at least one of our 5 labels
    except Exception as e:
        meta_ds = None
        st.caption(f"Could not load the dataset info ({type(e).__name__}). Needs internet or a local copy.")

    if meta_ds is not None:
        st.subheader("Step 1. One example is one ECG")
        n = st.slider("Pick an example", 1, len(meta_ds), 1)
        row = meta_ds.iloc[n - 1]
        x = load_ecg(base_ds, row.filename_lr)
        y = [int(c in row.labels) for c in CLASSES]

        st.markdown("**It has two parts. The first part, `x`, is the input: a grid of numbers.**")
        st.write("1000 rows by 12 columns. One row is one instant in time. One column is one sensor (lead). "
                 "First 5 rows:")
        first = pd.DataFrame(x[:5], columns=LEADS).round(3)
        first.insert(0, "row", range(1, 6))
        table(first)
        st.write("The grid is 100 rows per second, so 1000 rows is 10 seconds (those 5 rows are only 0.05 seconds). "
                 "Drawn as a line graph, the first 500 rows (5 seconds) of one column look like this:")
        fig, ax = plt.subplots(figsize=(8, 1.6))
        ax.plot(np.arange(500) / 100, x[:500, 1], color="black", lw=0.8)
        ax.set_yticks([]); ax.set_xlabel("seconds (lead II)", fontsize=8); ax.tick_params(labelsize=7)
        for sp in ("top", "right", "left"):
            ax.spines[sp].set_visible(False)
        fig.tight_layout(pad=0.4)
        st.pyplot(fig)

        st.markdown("**The second part, `y`, is the answer: five 1s and 0s.**")
        st.write("One slot per diagnosis. 1 means this ECG has it, 0 means it doesn't.")
        table(pd.DataFrame([y], columns=list(CLASSES)))

        st.subheader("Step 2. The dataset is a list of these examples")
        head = meta_ds.head(6)
        table(pd.DataFrame({"example": range(1, len(head) + 1),
                            "x (input)": "1000 x 12 numbers",
                            "y (answer)": [str([int(c in l) for c in CLASSES]) for l in head.labels]}))
        st.write(f"There are {len(meta_ds):,} examples in total. Stack all the x's and you get one big array. "
                 "Stack all the y's and you get another. The models only ever see one example at a time.")

        st.subheader("Step 3. Split the list into three piles")
        split = meta_ds.strat_fold.map(lambda f: "train" if f <= 8 else "validation" if f == 9 else "test")
        st.bar_chart(split.value_counts()[["train", "validation", "test"]], height=220)
        st.write("Like studying for an exam. Train is the practice problems the model learns from. "
                 "Validation is a quiz used to tune it. Test is the final exam, kept hidden until the end. "
                 "Some patients have more than one ECG, so the dataset's folds keep each patient's ECGs "
                 "together in one pile.")

    if meta_ds is not None:
        st.subheader("Step 4. How it is stored")
        st.code("""ptbxl_database.csv         one line per ECG: patient, age, diagnosis codes, fold, file name
records100/00000/
  00001_lr.hea             tiny text file: how to read the numbers
  00001_lr.dat             the numbers themselves (binary)""", language=None)
        st.write("Each ECG is a pair of files, and one CSV lists them all. Our code reads the CSV, opens each pair, "
                 "and builds x (the numbers) and y (the diagnosis codes turned into 1s and 0s).")


def raw_view(x, y=None):
    """Show exactly what goes into a model: the numbers, not the picture."""
    st.subheader("Raw input to the model")
    df = pd.DataFrame(x[:6], columns=LEADS).round(3)
    df.insert(0, "time step", range(6))
    table(df)
    st.write(f"x = {x.shape[0]} rows (time steps) by {x.shape[1]} columns (leads). Only the first 6 rows are shown. "
             "Each cell is a voltage.")
    if y is not None:
        st.write(f"y = {y}   (order: {', '.join(CLASSES)}; 1 means this ECG has that label)")


with tab_data:
    st.header("Sample ECGs")
    base = str(find_data() or WEB)
    try:
        meta = load_meta(base)
        left, right = st.columns([1, 3])
        with left:
            pick = st.selectbox("Diagnosis", list(CLASSES), format_func=lambda c: f"{c} - {CLASSES[c]}")
            subset = meta[meta.labels.apply(lambda l: pick in l)]
            n = st.slider("Example", 1, len(subset), 1)
            row = subset.iloc[n - 1]
            st.caption(f"ECG #{subset.index[n - 1]}, age {row.age:.0f}, {'F' if row.sex == 1 else 'M'}. "
                       f"Labels: {', '.join(row.labels)}")
        x = load_ecg(base, row.filename_lr)
        y = [int(c in row.labels) for c in CLASSES]
        with right:
            st.pyplot(plot_ecg(x), use_container_width=True)
    except Exception as e:
        st.caption(f"Could not load real ECGs ({type(e).__name__}). Needs internet and wfdb. "
                   "Showing a simulated ECG instead.")
        x, y = synthetic_ecg(), None
        st.pyplot(plot_ecg(x))
    st.write("Each trace is one lead. The sharp spike is the heartbeat (QRS), the small bump before it "
             "is the P wave, and the rounded bump after is the T wave. First 5 seconds shown.")
    raw_view(x, y)


# ---------------- How data goes in ----------------
@st.cache_data(show_spinner=False)
def example_ecg():
    try:
        base = str(find_data() or WEB)
        meta = load_meta(base)
        return load_ecg(base, meta[meta.labels.apply(lambda l: l == ["NORM"])].iloc[0].filename_lr), True
    except Exception:
        return synthetic_ecg(), False


def spectrogram(sig, n_fft=64, hop=8):
    """Same settings as our Spec2D models: 64-sample window, step 8, log of the magnitude."""
    p = np.pad(sig, n_fft // 2, mode="reflect")
    frames = np.stack([p[i:i + n_fft] * np.hanning(n_fft) for i in range(0, len(p) - n_fft + 1, hop)])
    return np.log1p(np.abs(np.fft.rfft(frames, axis=1))).T  # (33 frequencies, 126 frames)


def panel(col, title, models, text, draw):
    with col:
        st.subheader(title)
        st.caption(models)
        fig, ax = plt.subplots(figsize=(3.4, 2.6))
        draw(ax)
        ax.tick_params(labelsize=7)
        fig.tight_layout(pad=0.4)
        st.pyplot(fig, use_container_width=True)
        st.write(text)


with tab_how:
    st.header("How the data goes in, step by step")
    st.write("This follows our code in order. Nothing is a picture until step 5.")
    sig, real = example_ecg()
    lead = sig[:, 1]  # lead II

    st.subheader("Step 1. Read one ECG file")
    st.code("x = wfdb.rdsamp(path)[0].astype(np.float32)   # shape (1000, 12)", "python")
    st.write("One ECG is 1000 rows (10 seconds at 100 per second) by 12 columns (leads). Just numbers.")
    first = pd.DataFrame(sig[:4], columns=LEADS).round(3)
    first.insert(0, "time step", range(4))
    table(first)

    st.subheader("Step 2. Load all ECGs and their labels")
    st.code("signals, labels, folds = load_ptbxl(sampling_rate=100)\n"
            "# signals: (21430, 1000, 12)    labels: (21430, 5)", "python")
    st.write("Each label row is five 0/1 values, in the order NORM, MI, STTC, CD, HYP. "
             "They come from the diagnosis codes in ptbxl_database.csv.")

    st.subheader("Step 3. Split by fold")
    st.code("(X_train, y_train), (X_val, y_val), (X_test, y_test) = split_by_fold(signals, labels, folds)", "python")
    st.write("Uses the dataset's recommended folds, so no patient is in both train and test. "
             "The test set is 2,163 ECGs.")

    st.subheader("Step 4. Batch it and flip it")
    st.code("x = x.transpose(1, 2)   # (batch, 1000, 12) -> (batch, 12, 1000)", "python")
    st.write("The 12 leads become channels. This is what every model is handed.")

    st.subheader("Step 5. Each model reshapes it its own way")
    st.write("Most models use x as is. Three groups change it:")

    def d_cnn(ax):
        ax.imshow(((sig - sig.mean(0)) / (sig.std(0) + 1e-6)).T, aspect="auto", cmap="gray_r")
        ax.set_xlabel("time step (1 to 1000)", fontsize=8); ax.set_ylabel("lead (1 to 12)", fontsize=8)

    def d_seq(ax):
        ax.plot(lead[:100], color="black", lw=0.8)
        for i in range(0, 100, 4):
            ax.axvline(i, color="#99aabb", lw=0.5)
        ax.set_yticks([]); ax.set_xlabel("first second; each band is one step", fontsize=8)

    def d_spec(ax):
        ax.imshow(spectrogram(lead), origin="lower", aspect="auto", cmap="gray_r")
        ax.set_xlabel("time frame (126)", fontsize=8); ax.set_ylabel("frequency bin (33)", fontsize=8)

    def d_vit(ax):
        row = np.interp(np.linspace(0, len(lead) - 1, 224), np.arange(len(lead)), lead)
        ax.imshow(np.tile(row, (224, 1)), aspect="auto", cmap="gray_r")
        ax.set_xlabel("time (squeezed to 224)", fontsize=8); ax.set_ylabel("row (copied 224 times)", fontsize=8)

    a, b, c, d = st.columns(4)
    panel(a, "As is", "CNN, ResNet, Inception, SE, TCN, ConvNeXt, depthwise CNN",
          "Used unchanged: (12, 1000). The picture is the same table colored in.", d_cnn)
    panel(b, "Steps", "BiGRU, BiLSTM, CNN-Transformer",
          "Convs shrink time first, then the model reads the steps in order. "
          "BiGRU/BiLSTM: (64, 250). Transformer: (128, 125).", d_seq)
    panel(c, "Spectrogram", "Spectrogram CNN, ResNet18, EfficientNet",
          "Each lead becomes a frequency-by-time grid. All 12 stacked: (12, 33, 126).", d_spec)
    panel(d, "Square", "FastViT",
          "Time squeezed to 224, one row copied 224 times: (12, 224, 224). Looks like stripes.", d_vit)
    st.caption(("Real PTB-XL ECG (a normal one), lead II shown." if real else "Simulated ECG, not patient data.")
               + " Logistic regression uses none of these. It gets one flat row of summary numbers per ECG.")

    st.subheader("Step 6. Output")
    st.code("probs = torch.sigmoid(model(x))   # (batch, 5)\npred = (probs >= 0.5)", "python")
    st.write("Five numbers between 0 and 1, one per label, checked against y.")


# ---------------- Results ----------------
with tab_res:
    st.header("Results")
    results = pd.DataFrame(
        [("InceptionRes", 0.914, 0.782, 0.703), ("Inception", 0.911, 0.781, 0.687),
         ("SE-ResNet", 0.911, 0.782, 0.698), ("BiGRU", 0.910, 0.780, 0.695),
         ("TCN", 0.910, 0.784, 0.688), ("ResNet", 0.908, 0.777, 0.671),
         ("LSTM", 0.908, 0.771, 0.697), ("SE-CNN", 0.908, 0.774, 0.669),
         ("CNN", 0.906, 0.772, 0.666), ("CNN-Transformer", 0.905, 0.761, 0.689),
         ("BiLSTM", 0.905, 0.768, 0.675), ("Depthwise-Sep CNN", 0.901, 0.759, 0.673),
         ("ConvNeXt", 0.897, 0.755, 0.649), ("Spectrogram CNN", 0.890, 0.741, 0.650),
         ("Spectrogram ResNet18", 0.873, 0.716, 0.616), ("FastViT", 0.867, 0.698, 0.620),
         ("Spectrogram EfficientNet", 0.852, 0.679, 0.600),
         ("Logistic regression (baseline)", 0.859, 0.688, np.nan)],
        columns=["Model", "Macro AUC", "Macro PR-AUC", "Macro F1"],
    ).sort_values("Macro AUC", ascending=False)
    table(results, float_format="%.3f")
    st.write("")
    st.write("The top models are close together at about 0.91 AUC. Deep models on the raw signal "
             "beat logistic regression, spectrogram and pretrained image models did worse, "
             "and hypertrophy (HYP) is the hardest class.")

# ---------------- Why this ranking ----------------
G = ('bgcolor="white"; node [shape=box, fontname="Verdana", fontsize=10, style=filled, '
     'fillcolor="#dde6ee", color="#003366"]; edge [arrowsize=0.6, color="#003366"];')
LOSS = 'fillcolor="#f5c6c6"'  # red box = information thrown away

INCEPTION = f'''digraph {{ {G}
  x [label="12-lead ECG"]; a [label="conv k=3\\n(30 ms)"]; b [label="conv k=7\\n(70 ms)"];
  c [label="conv k=15\\n(150 ms)"]; d [label="max-pool\\n+ 1x1 conv"];
  cat [label="concatenate"]; two [label="2nd inception block"];
  add [label="add + ReLU", fillcolor="#ffe9b3"]; out [label="pool, 5 outputs"];
  x -> {{a b c d}} -> cat -> two -> add -> out;  x -> add [style=dashed, label=" skip"]; }}'''

BIGRU = f'''digraph {{ {G}
  x [label="12-lead ECG\\n(1000 samples)"]; f [label="conv + pool, twice\\n(time shrinks 4x)"];
  g [label="BiGRU\\nreads the beat sequence\\nforwards and backwards"]; p [label="mean + max pool"];
  o [label="5 outputs"]; x -> f -> g -> p -> o; }}'''

IMAGE = f'''digraph {{ {G}
  x [label="12-lead ECG\\n12 x 1000"];
  s1 [label="copy the one row\\n224 times", {LOSS}]; s2 [label="squeeze time\\n1000 -> 224 samples", {LOSS}];
  m1 [label="pretrained FastViT"];
  t1 [label="STFT, keep magnitude only\\n(up/down direction lost)", {LOSS}]; t2 [label="spectrogram image"];
  m2 [label="2D CNN / ResNet18 /\\nEfficientNet"]; o [label="5 outputs"];
  x -> s1 -> s2 -> m1 -> o;  x -> t1 -> t2 -> m2 -> o; }}'''


def kernel_fig():
    """One cartoon heartbeat with the time spans of the Inception kernels (100 Hz)."""
    x = synthetic_ecg()[10:100, 0]
    t = np.arange(10, 100) * 10  # ms
    fig, ax = plt.subplots(figsize=(12, 2.3))
    ax.plot(t, x, color="black", lw=1)
    for lab, tx, ty in [("P", 200, 0.28), ("QRS", 400, 1.05), ("T", 650, 0.45)]:
        ax.text(tx, ty, lab, ha="center", fontweight="bold")
    for start, width, y, lab in [(385, 30, -0.5, "k=3 (30 ms): sharp edges"), (365, 70, -0.72, "k=7 (70 ms): QRS"),
                                 (125, 150, -0.95, "k=15 (150 ms): P wave"), (575, 150, -0.95, "k=15 (150 ms): T wave")]:
        ax.add_patch(plt.Rectangle((start, y), width, 0.13, color="#003366"))
        ax.text(start + width + 8, y + 0.065, lab, va="center", fontsize=8)
    ax.set_ylim(-1.15, 1.25); ax.set_yticks([]); ax.set_xlabel("milliseconds", fontsize=8)
    ax.tick_params(labelsize=8)
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    fig.tight_layout(pad=0.3)
    return fig


with tab_why:
    st.header("Why the ranking looks like this")
    st.write("Models that read the raw signal at full resolution, at several time scales, did best. "
             "Models that turned the ECG into an image did worst. These are our likely explanations, "
             "based on how each model is built.")
    c1, c2, c3 = st.columns(3)
    with c1:
        st.subheader("Best: multi-scale + skip (0.914)")
        st.graphviz_chart(INCEPTION, use_container_width=False)
        st.write("ECG waves come in different widths: the QRS spike is short, the P and T waves are slow. "
                 "Inception runs several kernel sizes at once, so one layer sees all of them. "
                 "The skip connection helps the deeper stack train.")
    with c2:
        st.subheader("Middle: full signal (0.905 to 0.910)")
        st.graphviz_chart(BIGRU, use_container_width=False)
        st.write("CNN, ResNet, TCN, BiGRU and LSTM all read the raw 1000-sample signal without shrinking "
                 "it early, which gets most of the way. Their gaps are small, so the limit is probably "
                 "the data (about 17,000 training ECGs, labels that are not perfect), not the architecture.")
    with c3:
        st.subheader("Worst: ECG as an image (0.852 to 0.890)")
        st.graphviz_chart(IMAGE, use_container_width=False)
        st.write("FastViT sees one row copied into a square, with time squeezed about 4.5 times, so the sharp "
                 "QRS blurs. Spectrograms keep only magnitude and lose whether a wave points up or down, "
                 "which matters for MI and ST/T changes. ConvNeXt (0.897) also shrinks time 4x in its first layer.")
    st.pyplot(kernel_fig(), use_container_width=True)
    st.caption("Illustration with a simulated heartbeat, not patient data. Red boxes above mark steps that throw "
               "information away. Caveat: one training run per model and a 2,163-record test set, so gaps "
               "under about 0.01 are probably noise.")


st.markdown("<hr><small>Data: Wagner et al. (2020), PTB-XL, a large publicly available electrocardiography "
            "dataset. Scientific Data 7, 154. https://doi.org/10.1038/s41597-020-0495-6</small>",
            unsafe_allow_html=True)
