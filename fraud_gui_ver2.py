import os, io, json, threading
from datetime import datetime

import numpy as np
import pandas as pd
import joblib

import xgboost as xgb
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    roc_auc_score, average_precision_score,
    precision_recall_curve, roc_curve, f1_score
)

HAVE_IMBLEARN = True
try:
    from imblearn.over_sampling import BorderlineSMOTE
except Exception:
    HAVE_IMBLEARN = False

import tkinter as tk
from tkinter import ttk, filedialog, messagebox

USE_TTKBOOTSTRAP = True
try:
    import ttkbootstrap as tb
except Exception:
    USE_TTKBOOTSTRAP = False

from matplotlib.figure import Figure
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg


APP_TITLE = "FraudShield — Credit Card Fraud Detection (Tkinter)"
PKG_EXT = ".fraudpkg"
SEED = 42


def safe_log(widget, msg):
    widget.configure(state="normal")
    widget.insert("end", msg + "\n")
    widget.see("end")
    widget.configure(state="disabled")


def pick_id_col(df):
    if "id" in df.columns: return "id"
    if "Id" in df.columns: return "Id"
    return None


def detect_device(force="auto"):
    if force in ("cuda", "cpu"):
        return force
    return "cuda" if os.path.exists("/dev/nvidia0") else "cpu"


class ModelBundle:
    def __init__(self, scaler, top_idx, booster, features, id_col, target_col, threshold, meta=None):
        self.scaler = scaler
        self.top_idx = np.array(top_idx, dtype=int)
        self.booster = booster
        self.features = list(features)
        self.id_col = id_col
        self.target_col = target_col
        self.threshold = float(threshold)
        self.meta = meta or {}

    def save(self, path):
        booster_bytes = self.booster.save_raw()
        blob = {
            "scaler": self.scaler,
            "top_idx": self.top_idx,
            "booster_bytes": booster_bytes,
            "features": self.features,
            "id_col": self.id_col,
            "target_col": self.target_col,
            "threshold": self.threshold,
            "meta": self.meta,
            "version": "1.0"
        }
        joblib.dump(blob, path)

    @staticmethod
    def load(path):
        blob = joblib.load(path)
        booster = xgb.Booster()
        booster.load_model(bytearray(blob["booster_bytes"]))
        mb = ModelBundle(
            scaler=blob["scaler"],
            top_idx=blob["top_idx"],
            booster=booster,
            features=blob["features"],
            id_col=blob["id_col"],
            target_col=blob["target_col"],
            threshold=float(blob["threshold"]),
            meta=blob.get("meta", {})
        )
        return mb


class FraudApp:
    def __init__(self, root):
        self.root = root
        self.root.title(APP_TITLE)
        self.root.geometry("1280x800")

        self.train_df = None
        self.model_bundle: ModelBundle | None = None

        self._build_menu()
        self._build_main()

    def _build_menu(self):
        menubar = tk.Menu(self.root)

        file_menu = tk.Menu(menubar, tearoff=0)
        file_menu.add_command(label="Train model (Open CSV)…", command=self.action_open_train_csv)
        file_menu.add_command(label="Upload model package…", command=self.action_load_package)
        file_menu.add_separator()
        file_menu.add_command(label="Exit", command=self.root.quit)
        menubar.add_cascade(label="File", menu=file_menu)

        actions_menu = tk.Menu(menubar, tearoff=0)
        actions_menu.add_command(label="Train now", command=self.action_train_clicked)
        actions_menu.add_command(label="Test on new CSV…", command=self.action_test_clicked)
        menubar.add_cascade(label="Actions", menu=actions_menu)

        help_menu = tk.Menu(menubar, tearoff=0)
        help_menu.add_command(label="About", command=lambda: messagebox.showinfo("About", "FraudShield (Tkinter)"))
        menubar.add_cascade(label="Help", menu=help_menu)

        self.root.config(menu=menubar)

    def _build_main(self):
        NotebookCls = tb.Notebook if USE_TTKBOOTSTRAP else ttk.Notebook
        FrameCls = tb.Frame if USE_TTKBOOTSTRAP else ttk.Frame
        LabelCls = tb.Label if USE_TTKBOOTSTRAP else ttk.Label
        EntryCls = tb.Entry if USE_TTKBOOTSTRAP else ttk.Entry
        ButtonCls = tb.Button if USE_TTKBOOTSTRAP else ttk.Button
        CheckbuttonCls = tb.Checkbutton if USE_TTKBOOTSTRAP else ttk.Checkbutton
        ComboboxCls = tb.Combobox if USE_TTKBOOTSTRAP else ttk.Combobox
        ScaleCls = tb.Scale if USE_TTKBOOTSTRAP else ttk.Scale

        self.nb = NotebookCls(self.root)
        self.nb.pack(fill="both", expand=True, padx=6, pady=6)

        self.tab_eda = FrameCls(self.nb, padding=10)
        self.nb.add(self.tab_eda, text="EDA")

        r = 0
        LabelCls(self.tab_eda, text="File:").grid(row=r, column=0, sticky="w")
        self.eda_path_var = tk.StringVar()
        EntryCls(self.tab_eda, textvariable=self.eda_path_var, width=80).grid(row=r, column=1, sticky="we")
        ButtonCls(self.tab_eda, text="Browse…", command=self.action_open_train_csv).grid(row=r, column=2, padx=4)
        r += 1

        LabelCls(self.tab_eda, text="Feature:").grid(row=r, column=0, sticky="w")
        self.eda_feat_var = tk.StringVar()
        self.eda_feat_combo = ComboboxCls(self.tab_eda, values=[], textvariable=self.eda_feat_var, width=30)
        self.eda_feat_combo.grid(row=r, column=1, sticky="w")
        ButtonCls(self.tab_eda, text="Plot", command=self.eda_plot_feature).grid(row=r, column=2, padx=4)
        r += 1

        self.eda_text = tk.Text(self.tab_eda, height=10, wrap="word")
        self.eda_text.grid(row=r, column=0, columnspan=3, sticky="nsew", pady=4)
        self.eda_text.configure(state="disabled")
        r += 1

        self.eda_fig1 = Figure(figsize=(7,3.2), dpi=100)
        self.eda_ax1a = self.eda_fig1.add_subplot(1,2,1)
        self.eda_ax1b = self.eda_fig1.add_subplot(1,2,2)
        self.eda_canvas1 = FigureCanvasTkAgg(self.eda_fig1, master=self.tab_eda)
        self.eda_canvas1.get_tk_widget().grid(row=r, column=0, columnspan=3, sticky="nsew", pady=6)
        r += 1

        self.eda_fig2 = Figure(figsize=(7,3.2), dpi=100)
        self.eda_ax2 = self.eda_fig2.add_subplot(1,1,1)
        self.eda_canvas2 = FigureCanvasTkAgg(self.eda_fig2, master=self.tab_eda)
        self.eda_canvas2.get_tk_widget().grid(row=r, column=0, columnspan=3, sticky="nsew", pady=6)
        r += 1

        self.eda_fig3 = Figure(figsize=(7,3.2), dpi=100)
        self.eda_ax3 = self.eda_fig3.add_subplot(1,1,1)
        self.eda_canvas3 = FigureCanvasTkAgg(self.eda_fig3, master=self.tab_eda)
        self.eda_canvas3.get_tk_widget().grid(row=r, column=0, columnspan=3, sticky="nsew", pady=6)
        r += 1

        self.tab_eda.grid_rowconfigure(r-1, weight=1)
        self.tab_eda.grid_columnconfigure(1, weight=1)

        self.tab_train = FrameCls(self.nb, padding=10)
        self.nb.add(self.tab_train, text="Train")

        row = 0
        LabelCls(self.tab_train, text="Training CSV:").grid(row=row, column=0, sticky="w")
        self.train_path_var = tk.StringVar()
        EntryCls(self.tab_train, textvariable=self.train_path_var, width=70).grid(row=row, column=1, sticky="we")
        ButtonCls(self.tab_train, text="Browse…", command=self.action_open_train_csv).grid(row=row, column=2, padx=4)
        row += 1

        LabelCls(self.tab_train, text="Target column:").grid(row=row, column=0, sticky="w")
        self.target_var = tk.StringVar(value="Class")
        self.target_entry = EntryCls(self.tab_train, textvariable=self.target_var, width=20)
        self.target_entry.grid(row=row, column=1, sticky="w")
        row += 1

        LabelCls(self.tab_train, text="Device:").grid(row=row, column=0, sticky="w")
        self.device_var = tk.StringVar(value="auto")
        self.device_combo = ComboboxCls(self.tab_train, values=["auto", "cuda", "cpu"], textvariable=self.device_var, width=10)
        self.device_combo.grid(row=row, column=1, sticky="w")
        row += 1

        self.use_smote_var = tk.BooleanVar(value=True)
        self.smote_chk = CheckbuttonCls(self.tab_train, text="Use BorderlineSMOTE on TRAIN only", variable=self.use_smote_var)
        self.smote_chk.grid(row=row, column=0, columnspan=2, sticky="w")
        if not HAVE_IMBLEARN:
            self.smote_chk.configure(state="disabled")
        row += 1

        LabelCls(self.tab_train, text="Top-K features:").grid(row=row, column=0, sticky="w")
        self.topk_var = tk.IntVar(value=20)
        EntryCls(self.tab_train, textvariable=self.topk_var, width=10).grid(row=row, column=1, sticky="w")
        row += 1

        LabelCls(self.tab_train, text="Test size (0.2):").grid(row=row, column=0, sticky="w")
        self.test_size_var = tk.DoubleVar(value=0.2)
        EntryCls(self.tab_train, textvariable=self.test_size_var, width=10).grid(row=row, column=1, sticky="w")
        row += 1

        LabelCls(self.tab_train, text="Early stopping rounds:").grid(row=row, column=0, sticky="w")
        self.esr_var = tk.IntVar(value=10)
        EntryCls(self.tab_train, textvariable=self.esr_var, width=10).grid(row=row, column=1, sticky="w")
        row += 1

        ButtonCls(self.tab_train, text="Train model", command=self.action_train_clicked, bootstyle="success" if USE_TTKBOOTSTRAP else None).grid(row=row, column=0, pady=6, sticky="w")
        ButtonCls(self.tab_train, text="Save model package…", command=self.action_save_package, bootstyle="primary" if USE_TTKBOOTSTRAP else None).grid(row=row, column=1, pady=6, sticky="w")
        row += 1

        LabelCls(self.tab_train, text="Metrics / Logs:").grid(row=row, column=0, sticky="w")
        row += 1

        self.train_log = tk.Text(self.tab_train, height=10, wrap="word")
        self.train_log.grid(row=row, column=0, columnspan=3, sticky="nsew", pady=4)
        self.train_log.configure(state="disabled")
        row += 1

        self.fig = Figure(figsize=(6.5, 3.2), dpi=100)
        self.ax_roc = self.fig.add_subplot(1, 2, 1)
        self.ax_pr = self.fig.add_subplot(1, 2, 2)
        self.canvas = FigureCanvasTkAgg(self.fig, master=self.tab_train)
        self.canvas.get_tk_widget().grid(row=row, column=0, columnspan=3, sticky="nsew", pady=6)
        row += 1

        self.tab_train.grid_rowconfigure(row-1, weight=1)
        self.tab_train.grid_columnconfigure(1, weight=1)

        self.tab_pred = FrameCls(self.nb, padding=10)
        self.nb.add(self.tab_pred, text="Test / Inference")

        row = 0
        LabelCls(self.tab_pred, text="Status: ").grid(row=row, column=0, sticky="w")
        self.model_status_var = tk.StringVar(value="No model loaded.")
        LabelCls(self.tab_pred, textvariable=self.model_status_var).grid(row=row, column=1, sticky="w")
        row += 1

        LabelCls(self.tab_pred, text="New data CSV:").grid(row=row, column=0, sticky="w")
        self.test_path_var = tk.StringVar()
        EntryCls(self.tab_pred, textvariable=self.test_path_var, width=70).grid(row=row, column=1, sticky="we")
        ButtonCls(self.tab_pred, text="Browse…", command=self.action_browse_test_csv).grid(row=row, column=2, padx=4)
        row += 1

        LabelCls(self.tab_pred, text="Threshold:").grid(row=row, column=0, sticky="w")
        self.thr_var = tk.DoubleVar(value=0.50)
        EntryCls(self.tab_pred, textvariable=self.thr_var, width=10).grid(row=row, column=1, sticky="w")
        row += 1

        ButtonCls(self.tab_pred, text="Predict & Export CSV", command=self.action_test_clicked, bootstyle="primary" if USE_TTKBOOTSTRAP else None).grid(row=row, column=0, pady=6, sticky="w")
        row += 1

        self.pred_log = tk.Text(self.tab_pred, height=12, wrap="word")
        self.pred_log.grid(row=row, column=0, columnspan=3, sticky="nsew", pady=4)
        self.pred_log.configure(state="disabled")
        row += 1

        self.tab_pred.grid_rowconfigure(row-1, weight=1)
        self.tab_pred.grid_columnconfigure(1, weight=1)

    def action_open_train_csv(self):
        path = filedialog.askopenfilename(title="Select training CSV", filetypes=[("CSV","*.csv")])
        if not path: return
        try:
            df = pd.read_csv(path)
            self.train_df = df
            self.train_path_var.set(path)
            self.eda_path_var.set(path)
            safe_log(self.train_log, f"Loaded training CSV: {path} (shape={df.shape})")
            if "Class" in df.columns:
                self.target_var.set("Class")
            self.update_eda()
        except Exception as e:
            messagebox.showerror("Error", f"Cannot load CSV: {e}")

    def action_save_package(self):
        if not self.model_bundle:
            messagebox.showwarning("No model", "Please train or load a model first.")
            return
        default = f"fraud_model_{datetime.now().strftime('%Y%m%d_%H%M%S')}{PKG_EXT}"
        path = filedialog.asksaveasfilename(defaultextension=PKG_EXT, initialfile=default, filetypes=[("Fraud Model Package", f"*{PKG_EXT}")])
        if not path: return
        try:
            self.model_bundle.save(path)
            messagebox.showinfo("Saved", f"Model package saved:\n{path}")
        except Exception as e:
            messagebox.showerror("Error", f"Save failed: {e}")

    def action_load_package(self):
        path = filedialog.askopenfilename(title="Load model package", filetypes=[("Fraud Model Package", f"*{PKG_EXT}"), ("All files","*.*")])
        if not path: return
        try:
            self.model_bundle = ModelBundle.load(path)
            self.model_status_var.set(f"Loaded: {os.path.basename(path)} | threshold={self.model_bundle.threshold:.2f}")
            self.thr_var.set(self.model_bundle.threshold)
            safe_log(self.pred_log, f"Model loaded. Features: {len(self.model_bundle.features)}, top_idx len={len(self.model_bundle.top_idx)}")
        except Exception as e:
            messagebox.showerror("Error", f"Load failed: {e}")

    def action_browse_test_csv(self):
        path = filedialog.askopenfilename(title="Select test CSV", filetypes=[("CSV","*.csv")])
        if path:
            self.test_path_var.set(path)

    def action_train_clicked(self):
        if self.train_df is None and not self.train_path_var.get():
            messagebox.showwarning("Training CSV", "Please choose a training CSV.")
            return
        if self.train_df is None:
            try:
                self.train_df = pd.read_csv(self.train_path_var.get())
                self.eda_path_var.set(self.train_path_var.get())
                self.update_eda()
            except Exception as e:
                messagebox.showerror("Error", f"Cannot load CSV: {e}")
                return
        threading.Thread(target=self._train_worker, daemon=True).start()

    def _train_worker(self):
        df = self.train_df.copy()
        target_col = self.target_var.get().strip()
        if target_col not in df.columns:
            messagebox.showerror("Error", f"Target column '{target_col}' not found in CSV.")
            return
        id_col = pick_id_col(df)

        features = [c for c in df.columns if c not in [target_col, id_col] if c is not None] if id_col else [c for c in df.columns if c != target_col]

        X = df[features].values.astype(np.float32)
        y = df[target_col].astype(int).values

        safe_log(self.train_log, f"Features: {len(features)} | Positive rate: {100*np.mean(y):.4f}%")

        if X.shape[1] >= 2:
            scaler = StandardScaler()
            X[:, [0, -1]] = scaler.fit_transform(X[:, [0, -1]])
        else:
            scaler = StandardScaler()

        test_size = float(self.test_size_var.get())
        X_tr, X_val, y_tr, y_val = train_test_split(X, y, test_size=test_size, stratify=y, random_state=SEED)

        device = detect_device(self.device_var.get())
        safe_log(self.train_log, f"Training pre-model on device={device} …")

        pre_model = xgb.XGBClassifier(
            n_estimators=100, max_depth=6, learning_rate=0.05,
            tree_method="hist", device=device,
            random_state=SEED, eval_metric="logloss"
        )
        pre_model.fit(X_tr, y_tr)
        importances = pre_model.feature_importances_
        k = max(1, min(int(self.topk_var.get()), X_tr.shape[1]))
        top_idx = np.argsort(importances)[::-1][:k]

        X_tr_top = X_tr[:, top_idx]
        X_val_top = X_val[:, top_idx]

        use_smote = self.use_smote_var.get() and HAVE_IMBLEARN
        if use_smote:
            safe_log(self.train_log, "Applying BorderlineSMOTE on TRAIN only …")
            sm = BorderlineSMOTE(random_state=SEED, k_neighbors=5)
            X_tr_fit, y_tr_fit = sm.fit_resample(X_tr_top, y_tr)
        else:
            X_tr_fit, y_tr_fit = X_tr_top, y_tr

        esr = int(self.esr_var.get())
        final_model = xgb.XGBClassifier(
            n_estimators=200, max_depth=8, learning_rate=0.05,
            tree_method="hist", device=device,
            random_state=SEED, eval_metric="logloss",
            early_stopping_rounds=esr
        )

        if not use_smote:
            n_pos = int((y_tr == 1).sum()); n_neg = int((y_tr == 0).sum())
            spw = (n_neg / max(1, n_pos)) if n_pos > 0 else 1.0
            final_model.set_params(scale_pos_weight=spw)
            safe_log(self.train_log, f"Using scale_pos_weight={spw:.2f} (fallback, no imblearn).")

        safe_log(self.train_log, "Training final model …")
        final_model.fit(X_tr_fit, y_tr_fit, eval_set=[(X_val_top, y_val)], verbose=False)

        booster = final_model.get_booster()
        probs_val = booster.predict(xgb.DMatrix(X_val_top))
        roc = roc_auc_score(y_val, probs_val)
        pr = average_precision_score(y_val, probs_val)

        ths = np.linspace(0.01, 0.99, 99)
        f1s = [f1_score(y_val, (probs_val >= t).astype(int)) for t in ths]
        best_thr = float(ths[int(np.argmax(f1s))])

        safe_log(self.train_log, f"ROC-AUC={roc:.4f} | PR-AUC={pr:.4f} | Best threshold(F1)={best_thr:.2f}")

        fpr, tpr, _ = roc_curve(y_val, probs_val)
        prec, rec, _ = precision_recall_curve(y_val, probs_val)
        self.ax_roc.clear(); self.ax_pr.clear()
        self.ax_roc.plot(fpr, tpr, label=f"AUC={roc:.3f}")
        self.ax_roc.plot([0,1],[0,1],'--',alpha=0.5)
        self.ax_roc.set_title("ROC"); self.ax_roc.set_xlabel("FPR"); self.ax_roc.set_ylabel("TPR"); self.ax_roc.legend()
        self.ax_pr.plot(rec, prec, label=f"PR-AUC={pr:.3f}")
        self.ax_pr.set_title("Precision-Recall"); self.ax_pr.set_xlabel("Recall"); self.ax_pr.set_ylabel("Precision"); self.ax_pr.legend()
        self.canvas.draw()

        meta = {
            "trained_at": datetime.now().isoformat(timespec="seconds"),
            "use_smote": use_smote,
            "top_k": int(k),
            "test_size": float(test_size),
            "device": device
        }
        self.model_bundle = ModelBundle(
            scaler=scaler, top_idx=top_idx, booster=booster,
            features=features, id_col=pick_id_col(self.train_df), target_col=target_col,
            threshold=best_thr, meta=meta
        )
        self.model_status_var.set(f"Trained model in memory | threshold={best_thr:.2f}")
        self.thr_var.set(best_thr)

        safe_log(self.train_log, "Training done. You can now Save model package.")

    def action_test_clicked(self):
        if self.model_bundle is None:
            messagebox.showwarning("No model", "Please train or upload a model first.")
            return
        path = self.test_path_var.get()
        if not path or not os.path.exists(path):
            path = filedialog.askopenfilename(title="Select test CSV", filetypes=[("CSV","*.csv")])
            if not path: return
            self.test_path_var.set(path)
        try:
            df = pd.read_csv(path)
        except Exception as e:
            messagebox.showerror("Error", f"Cannot load CSV: {e}")
            return

        mb = self.model_bundle
        id_col = pick_id_col(df)
        if id_col is None:
            messagebox.showerror("Error", "CSV must contain id/Id column.")
            return

        missing = [c for c in mb.features if c not in df.columns]
        if missing:
            messagebox.showerror("Error", f"Missing required features in CSV:\n{missing[:10]}{' …' if len(missing)>10 else ''}")
            return

        X = df[mb.features].values.astype(np.float32)

        if X.shape[1] >= 2:
            X[:, [0, -1]] = mb.scaler.transform(X[:, [0, -1]])

        X_top = X[:, mb.top_idx]

        probs = mb.booster.predict(xgb.DMatrix(X_top))
        thr = float(self.thr_var.get() if self.thr_var.get() > 0 else mb.threshold)
        preds = (probs >= thr).astype(int)

        out = pd.DataFrame({id_col: df[id_col].values, "Probability": probs, "Class": preds})
        save_path = filedialog.asksaveasfilename(
            defaultextension=".csv", initialfile="predictions.csv",
            filetypes=[("CSV","*.csv")], title="Save predictions"
        )
        if not save_path: return
        out.to_csv(save_path, index=False)

        flagged = int((out["Class"]==1).sum())
        safe_log(self.pred_log, f"Saved predictions: {save_path}")
        safe_log(self.pred_log, f"Threshold={thr:.2f} → Flagged: {flagged}/{len(out)} rows")

    def update_eda(self):
        if self.train_df is None: return
        df = self.train_df
        self.eda_text.configure(state="normal")
        self.eda_text.delete("1.0", "end")
        tgt = self.target_var.get().strip()
        shape = f"Shape: {df.shape[0]} rows × {df.shape[1]} cols"
        num_cols = df.select_dtypes(include=[np.number]).columns.tolist()
        miss = df.isna().mean().sort_values(ascending=False) * 100
        lines = [shape]
        if tgt in df.columns:
            vc = df[tgt].value_counts(dropna=False)
            pr = (vc / len(df) * 100).round(4)
            lines.append(f"Target '{tgt}': " + "; ".join([f"{int(k)}={int(vc[k])} ({pr[k]}%)" for k in vc.index if pd.notna(k)]))
        if len(miss) > 0 and miss.iloc[0] > 0:
            top_miss = miss[miss > 0][:15]
            lines.append("Top missing (%): " + ", ".join([f"{c}:{top_miss[c]:.2f}%" for c in top_miss.index]))
        desc = df[num_cols].describe().T if len(num_cols) else pd.DataFrame()
        self.eda_text.insert("end", "\n".join(lines) + "\n")
        if not desc.empty:
            self.eda_text.insert("end", "\n" + desc.iloc[:10][["mean","std","min","25%","50%","75%","max"]].round(4).to_string())
        self.eda_text.configure(state="disabled")

        self.eda_ax1a.clear()
        if tgt in df.columns:
            vc = df[tgt].value_counts()
            xs = [str(int(x)) for x in vc.index if pd.notna(x)]
            ys = [int(vc[x]) for x in vc.index if pd.notna(x)]
            self.eda_ax1a.bar(xs, ys)
            self.eda_ax1a.set_title("Class distribution")
        else:
            self.eda_ax1a.text(0.5, 0.5, "No target column", ha="center", va="center")
            self.eda_ax1a.set_axis_off()

        self.eda_ax1b.clear()
        if len(miss) > 0 and miss.iloc[0] > 0:
            top_m = miss[miss > 0][:15]
            self.eda_ax1b.barh(range(len(top_m)), list(top_m.values)[::-1])
            self.eda_ax1b.set_yticks(range(len(top_m)))
            self.eda_ax1b.set_yticklabels(list(top_m.index)[::-1])
            self.eda_ax1b.set_title("Missing (%)")
        else:
            self.eda_ax1b.text(0.5, 0.5, "No missing", ha="center", va="center")
            self.eda_ax1b.set_axis_off()
        self.eda_canvas1.draw()

        self.eda_ax2.clear()
        sub_cols = num_cols[:15]
        if len(sub_cols) >= 2:
            corr = df[sub_cols].corr().values
            im = self.eda_ax2.imshow(corr, vmin=-1, vmax=1, cmap="coolwarm")
            self.eda_ax2.set_xticks(range(len(sub_cols)))
            self.eda_ax2.set_yticks(range(len(sub_cols)))
            self.eda_ax2.set_xticklabels(sub_cols, rotation=90)
            self.eda_ax2.set_yticklabels(sub_cols)
            self.eda_ax2.set_title("Correlation (subset)")
            self.eda_fig2.colorbar(im, ax=self.eda_ax2, fraction=0.046, pad=0.04)
        else:
            self.eda_ax2.text(0.5, 0.5, "Not enough numeric columns", ha="center", va="center")
            self.eda_ax2.set_axis_off()
        self.eda_canvas2.draw()

        self.eda_feat_combo.configure(values=num_cols)
        if len(num_cols):
            self.eda_feat_var.set(num_cols[0])
            self.eda_plot_feature()

    def eda_plot_feature(self):
        if self.train_df is None: return
        col = self.eda_feat_var.get()
        if not col or col not in self.train_df.columns: return
        s = self.train_df[col].dropna()
        self.eda_ax3.clear()
        if s.dtype.kind in "biufc":
            self.eda_ax3.hist(s.values, bins=50)
            self.eda_ax3.set_title(f"Histogram: {col}")
        else:
            vc = s.astype(str).value_counts().head(20)
            self.eda_ax3.bar(vc.index.tolist(), vc.values.tolist())
            self.eda_ax3.set_title(f"Top categories: {col}")
            self.eda_ax3.tick_params(axis='x', rotation=90)
        self.eda_canvas3.draw()

def main():
    if USE_TTKBOOTSTRAP:
        app = tb.Window(title=APP_TITLE, themename="flatly")
    else:
        app = tk.Tk()
    FraudApp(app)
    app.mainloop()

if __name__ == "__main__":
    main()
