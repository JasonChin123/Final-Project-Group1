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


tab_bg, tab_data, tab_res, tab_why = st.tabs(["Home", "Sample ECGs", "Results", "Why this ranking"])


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
        with right:
            st.pyplot(plot_ecg(load_ecg(base, row.filename_lr)), use_container_width=True)
    except Exception as e:
        st.caption(f"Could not load real ECGs ({type(e).__name__}). Needs internet and wfdb. "
                   "Showing a simulated ECG instead.")
        st.pyplot(plot_ecg(synthetic_ecg()))
    st.write("Each trace is one lead. The sharp spike is the heartbeat (QRS), the small bump before it "
             "is the P wave, and the rounded bump after is the T wave. First 5 seconds shown.")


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