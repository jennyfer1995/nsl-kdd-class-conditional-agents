"""NSL-KDD loading and preprocessing (Section 3.2-3.3 of the paper)."""
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.preprocessing import MinMaxScaler
from sklearn.utils.class_weight import compute_class_weight

COLUMNS = [
    "duration", "protocol_type", "service", "flag", "src_bytes", "dst_bytes", "land",
    "wrong_fragment", "urgent", "hot", "num_failed_logins", "logged_in", "num_compromised",
    "root_shell", "su_attempted", "num_root", "num_file_creations", "num_shells",
    "num_access_files", "num_outbound_cmds", "is_host_login", "is_guest_login", "count",
    "srv_count", "serror_rate", "srv_serror_rate", "rerror_rate", "srv_rerror_rate",
    "same_srv_rate", "diff_srv_rate", "srv_diff_host_rate", "dst_host_count",
    "dst_host_srv_count", "dst_host_same_srv_rate", "dst_host_diff_srv_rate",
    "dst_host_same_src_port_rate", "dst_host_srv_diff_host_rate", "dst_host_serror_rate",
    "dst_host_srv_serror_rate", "dst_host_rerror_rate", "dst_host_srv_rerror_rate",
    "label", "difficulty",
]
CATEGORICAL = ["protocol_type", "service", "flag"]

# Mapping of the raw NSL-KDD attack labels (train + test) to the four attack families.
ATTACK_FAMILY = {
    # DoS
    "back": "DoS", "land": "DoS", "neptune": "DoS", "pod": "DoS", "smurf": "DoS",
    "teardrop": "DoS", "apache2": "DoS", "mailbomb": "DoS", "processtable": "DoS",
    "udpstorm": "DoS",
    # Probe
    "ipsweep": "Probe", "nmap": "Probe", "portsweep": "Probe", "satan": "Probe",
    "mscan": "Probe", "saint": "Probe",
    # R2L
    "ftp_write": "R2L", "guess_passwd": "R2L", "imap": "R2L", "multihop": "R2L",
    "phf": "R2L", "spy": "R2L", "warezclient": "R2L", "warezmaster": "R2L",
    "named": "R2L", "sendmail": "R2L", "snmpgetattack": "R2L", "snmpguess": "R2L",
    "worm": "R2L", "xlock": "R2L", "xsnoop": "R2L",
    # U2R
    "buffer_overflow": "U2R", "loadmodule": "U2R", "perl": "U2R", "rootkit": "U2R",
    "httptunnel": "U2R", "ps": "U2R", "sqlattack": "U2R", "xterm": "U2R",
}
CLASSES = ["Normal", "DoS", "Probe", "R2L", "U2R"]


def load_raw(data_dir="data"):
    d = Path(data_dir)
    train = pd.read_csv(d / "KDDTrain+.txt", header=None, names=COLUMNS)
    test = pd.read_csv(d / "KDDTest+.txt", header=None, names=COLUMNS)
    return train, test


def family(label):
    if label == "normal":
        return "Normal"
    if label not in ATTACK_FAMILY:
        raise KeyError(f"Unmapped attack label: {label}")
    return ATTACK_FAMILY[label]


def preprocess(train, test):
    """One-hot encode over the shared category vocabulary, min-max scale on train only,
    and build binary and 5-class labels. Returns a dict of arrays and metadata."""
    report = {
        "train_duplicates": int(train.drop(columns=["difficulty"]).duplicated().sum()),
        "test_duplicates": int(test.drop(columns=["difficulty"]).duplicated().sum()),
    }
    y5_tr = train["label"].map(family)
    y5_te = test["label"].map(family)
    Xtr = train.drop(columns=["label", "difficulty"])
    Xte = test.drop(columns=["label", "difficulty"])

    # One-hot over the union of category values (vocabulary only; no test statistics are used)
    both = pd.concat([Xtr, Xte], keys=["tr", "te"])
    both = pd.get_dummies(both, columns=CATEGORICAL, dtype=float)
    Xtr, Xte = both.loc["tr"].copy(), both.loc["te"].copy()

    scaler = MinMaxScaler().fit(Xtr)  # fit on training data only
    Xtr = pd.DataFrame(scaler.transform(Xtr), columns=Xtr.columns)
    Xte = pd.DataFrame(scaler.transform(Xte), columns=Xte.columns)

    cls_idx = {c: i for i, c in enumerate(CLASSES)}
    out = dict(
        X_train=Xtr, X_test=Xte,
        y5_train=y5_tr.map(cls_idx).to_numpy(), y5_test=y5_te.map(cls_idx).to_numpy(),
        y2_train=(y5_tr != "Normal").astype(int).to_numpy(),
        y2_test=(y5_te != "Normal").astype(int).to_numpy(),
        feature_names=list(Xtr.columns),
    )
    weights = compute_class_weight("balanced", classes=np.arange(len(CLASSES)), y=out["y5_train"])
    report.update(
        n_train=len(Xtr), n_test=len(Xte), n_features_encoded=Xtr.shape[1],
        train_counts={c: int((out["y5_train"] == i).sum()) for i, c in enumerate(CLASSES)},
        test_counts={c: int((out["y5_test"] == i).sum()) for i, c in enumerate(CLASSES)},
        class_weights={c: round(float(w), 3) for c, w in zip(CLASSES, weights)},
    )
    out["report"] = report
    return out
