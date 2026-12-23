"""
AI312 - Assignment (5) Mini Project
ANN in AI applications: MLP regression for house-price prediction
Dataset: California Housing Prices (Kaggle: camnugent/california-housing-prices, 20,640 rows)

1 Sarah Mohamed Ayman 24030300
2 Mennatallah Mohamed Mahdi 24030258
3 Abdelrahman Sameh Meryt 24030187

Usage:  python ANN_MLP_Housing.py [path/to/housing.csv]
If no path is given, housing.csv is downloaded automatically (same file as on Kaggle).
"""
import os, sys, time, urllib.request, warnings
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split, cross_val_score, KFold
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import make_pipeline
from sklearn.neural_network import MLPRegressor
from sklearn.linear_model import LinearRegression
from sklearn.dummy import DummyRegressor
from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error
warnings.filterwarnings("ignore")
SEED = 42
URL = "https://raw.githubusercontent.com/ageron/handson-ml2/master/datasets/housing/housing.csv"

# ===== 1. Load the public (Kaggle) dataset =====
path = sys.argv[1] if len(sys.argv) > 1 else "housing.csv"
if not os.path.exists(path):
    urllib.request.urlretrieve(URL, path)
df = pd.read_csv(path)
print(f"Dataset: {df.shape[0]} rows, {df.shape[1]} columns")
print("Missing values:", df.isna().sum()[df.isna().sum() > 0].to_dict())
print(df.describe().T[["mean", "std", "min", "max"]].round(2).to_string())

target = "median_house_value"
y = df[target].values / 1000.0                       # price in thousands of dollars
X = df.drop(columns=[target])
num_cols = [c for c in X.columns if c != "ocean_proximity"]

# ===== 2. Split: 60% train / 20% validation / 20% test =====
X_tmp, X_te, y_tmp, y_te = train_test_split(X, y, test_size=0.2, random_state=SEED)
X_tr, X_va, y_tr, y_va = train_test_split(X_tmp, y_tmp, test_size=0.25, random_state=SEED)
print(f"\nTrain {len(X_tr)} | Validation {len(X_va)} | Test {len(X_te)}")

def preprocessor():
    return ColumnTransformer([
        ("num", make_pipeline(SimpleImputer(strategy="median"), StandardScaler()), num_cols),
        ("cat", OneHotEncoder(handle_unknown="ignore"), ["ocean_proximity"])])

prep = preprocessor().fit(X_tr)                      # fitted on training data only
Xs_tr, Xs_va, Xs_te = (prep.transform(d) for d in (X_tr, X_va, X_te))
ysc = StandardScaler().fit(y_tr.reshape(-1, 1))      # scale the target for stable training
f = lambda a: ysc.transform(np.asarray(a).reshape(-1, 1)).ravel()
inv = lambda a: ysc.inverse_transform(np.asarray(a).reshape(-1, 1)).ravel()
feat_names = num_cols + list(prep.named_transformers_["cat"].get_feature_names_out(["ocean_proximity"]))
print("Input features after encoding:", Xs_tr.shape[1])

def report(name, model_pred, y_true):
    rmse = mean_squared_error(y_true, model_pred) ** 0.5
    return dict(name=name, r2=r2_score(y_true, model_pred), rmse=rmse,
                mae=mean_absolute_error(y_true, model_pred))

# ===== 3. Compare MLP architectures with 3-fold CV (on train+validation) =====
configs = {"(16)": (16,), "(32)": (32,), "(64)": (64,), "(32,16)": (32, 16),
           "(64,32)": (64, 32), "(128,64)": (128, 64)}
Xs_tmp = prep.transform(X_tmp)
y_tmp_s = f(y_tmp)
cv = KFold(3, shuffle=True, random_state=SEED)
print("\nArchitecture search (3-fold CV, R2 on 80% of the data):")
cv_res = {}
for name, hl in configs.items():
    m = MLPRegressor(hidden_layer_sizes=hl, max_iter=300, early_stopping=True,
                     n_iter_no_change=15, random_state=SEED)
    t0 = time.perf_counter()
    s = cross_val_score(m, Xs_tmp, y_tmp_s, cv=cv, scoring="r2")
    cv_res[name] = (s.mean(), s.std(), time.perf_counter() - t0)
    print(f"  hidden={name:<9} R2={s.mean():.4f} +/- {s.std():.4f}   ({cv_res[name][2]:.1f} s)")
best_name = max(cv_res, key=lambda k: cv_res[k][0])
best_hl = configs[best_name]
print("Best architecture:", best_name)

# ===== 4. Learning curves (epoch by epoch) =====
def learning_curve(hl, alpha, epochs=100):
    m = MLPRegressor(hidden_layer_sizes=hl, alpha=alpha, random_state=SEED)
    tr, va = [], []
    for _ in range(epochs):
        m.partial_fit(Xs_tr, f(y_tr))
        tr.append(mean_squared_error(f(y_tr), m.predict(Xs_tr)))
        va.append(mean_squared_error(f(y_va), m.predict(Xs_va)))
    return np.array(tr), np.array(va)
tr_c, va_c = learning_curve(best_hl, 1e-4)
best_epoch = int(np.argmin(va_c)) + 1
print(f"\nLearning curve: lowest validation MSE {va_c.min():.4f} at epoch {best_epoch} "
      f"(train MSE then {tr_c[best_epoch-1]:.4f}); at epoch 100: train {tr_c[-1]:.4f}, validation {va_c[-1]:.4f}")

# ===== 5. Final model and TEST evaluation =====
XS_fit = np.vstack([Xs_tr, Xs_va]); y_fit = np.concatenate([y_tr, y_va])
def make_final(seed):
    return MLPRegressor(hidden_layer_sizes=best_hl, alpha=1e-3, early_stopping=True,
                        validation_fraction=0.15, n_iter_no_change=20, max_iter=500, random_state=seed)
final = make_final(SEED).fit(XS_fit, f(y_fit))
pred_te = inv(final.predict(Xs_te))
pred_fit = inv(final.predict(XS_fit))
r_tr = report("train", pred_fit, y_fit); r_te = report("test", pred_te, y_te)
print(f"\nFINAL MLP {best_hl}: stopped after {final.n_iter_} epochs")
print(f"  Train: R2={r_tr['r2']:.4f}  RMSE=${r_tr['rmse']:.1f}k  MAE=${r_tr['mae']:.1f}k")
print(f"  TEST : R2={r_te['r2']:.4f}  RMSE=${r_te['rmse']:.1f}k  MAE=${r_te['mae']:.1f}k")

# ===== 6. Baselines =====
base = report("mean", DummyRegressor().fit(Xs_tr, y_tr).predict(Xs_te), y_te)
lin = report("linear", LinearRegression().fit(XS_fit, y_fit).predict(Xs_te), y_te)
print(f"Baseline (always predict the mean) : R2={base['r2']:.4f}  RMSE=${base['rmse']:.1f}k  MAE=${base['mae']:.1f}k")
print(f"Linear regression                  : R2={lin['r2']:.4f}  RMSE=${lin['rmse']:.1f}k  MAE=${lin['mae']:.1f}k")
prep_ns = ColumnTransformer([("num", SimpleImputer(strategy="median"), num_cols),
                             ("cat", OneHotEncoder(handle_unknown="ignore"), ["ocean_proximity"])]).fit(X_tr)
unsc = MLPRegressor(hidden_layer_sizes=best_hl, max_iter=300, early_stopping=True, n_iter_no_change=20, random_state=SEED)
unsc.fit(prep_ns.transform(pd.concat([X_tr, X_va])), y_fit)
r_un = report("unscaled", unsc.predict(prep_ns.transform(X_te)), y_te)
print(f"Same MLP WITHOUT feature scaling   : R2={r_un['r2']:.4f}  RMSE=${r_un['rmse']:.1f}k  MAE=${r_un['mae']:.1f}k")

# ===== 7. Stability over 10 random initializations =====
r2s = []
for s in range(10):
    m = make_final(s).fit(XS_fit, f(y_fit))
    r2s.append(r2_score(y_te, inv(m.predict(Xs_te))))
print(f"Test R2 over 10 random initializations: mean {np.mean(r2s):.4f}, std {np.std(r2s):.4f}, "
      f"min {np.min(r2s):.4f}, max {np.max(r2s):.4f}")

# ===== 8. Which inputs matter? (permutation importance: RMSE increase when a feature is shuffled) =====
rng = np.random.default_rng(SEED)
base_rmse = mean_squared_error(y_te, pred_te) ** 0.5
imp = np.zeros(Xs_te.shape[1])
for j in range(Xs_te.shape[1]):
    vals = []
    for _ in range(5):
        Xp = Xs_te.copy(); Xp[:, j] = rng.permutation(Xp[:, j])
        vals.append(mean_squared_error(y_te, inv(final.predict(Xp))) ** 0.5 - base_rmse)
    imp[j] = np.mean(vals)
order = np.argsort(-imp)
print("\nPermutation importance (increase of test RMSE in $k when a feature is shuffled):")
for i in order[:8]:
    print(f"  {feat_names[i]:<28}+{imp[i]:.1f}")

# error analysis
err = pred_te - y_te
capped = y_te >= 500
print(f"\nMAE on houses priced below $500k : ${np.abs(err[~capped]).mean():.1f}k")
print(f"MAE on houses at the $500k cap   : ${np.abs(err[capped]).mean():.1f}k  ({capped.sum()} houses)")
print(f"Share of predictions within $50k of the true price: {(np.abs(err) <= 50).mean()*100:.1f}%")

# ===== 9. Figures =====
fig, ax = plt.subplots(1, 3, figsize=(15, 4.4))
ax[0].hist(y, bins=60, color="tab:blue"); ax[0].set_title("House value distribution"); ax[0].set_xlabel("Median house value ($ thousands)")
sc = ax[1].scatter(df.longitude, df.latitude, c=y, s=3, cmap="viridis")
ax[1].set_title("Location vs price"); ax[1].set_xlabel("Longitude"); ax[1].set_ylabel("Latitude"); plt.colorbar(sc, ax=ax[1], label="$k")
ax[2].scatter(df.median_income, y, s=2, alpha=.3, color="tab:red"); ax[2].set_title("Income vs price")
ax[2].set_xlabel("Median income (x $10k)"); ax[2].set_ylabel("Median house value ($k)")
fig.tight_layout(); fig.savefig("fig_data.png", dpi=130); plt.close(fig)

fig, ax = plt.subplots(figsize=(8, 4.2))
names = list(cv_res); means = [cv_res[n][0] for n in names]; stds = [cv_res[n][1] for n in names]
ax.bar(names, means, yerr=stds, capsize=4, color=["tab:green" if n == best_name else "tab:blue" for n in names])
ax.set_ylim(min(means) - 0.05, max(means) + 0.03); ax.set_ylabel("3-fold CV  R2"); ax.set_xlabel("Hidden layers")
ax.set_title("Comparison of MLP architectures"); ax.grid(axis="y", alpha=.3)
fig.tight_layout(); fig.savefig("fig_architectures.png", dpi=130); plt.close(fig)

fig, ax = plt.subplots(figsize=(7.5, 4.2))
ax.plot(range(1, 101), tr_c, label="Train MSE"); ax.plot(range(1, 101), va_c, label="Validation MSE")
ax.axvline(best_epoch, color="gray", ls="--", label=f"lowest validation MSE (epoch {best_epoch})")
ax.set_xlabel("Epoch"); ax.set_ylabel("MSE (scaled target)"); ax.set_title("Learning curves"); ax.legend(); ax.grid(alpha=.3)
fig.tight_layout(); fig.savefig("fig_learning.png", dpi=130); plt.close(fig)

fig, ax = plt.subplots(1, 2, figsize=(12, 4.8))
ax[0].scatter(y_te, pred_te, s=4, alpha=.35, color="tab:purple")
ax[0].plot([0, 520], [0, 520], "k--", label="perfect prediction")
ax[0].set_xlabel("True price ($k)"); ax[0].set_ylabel("Predicted price ($k)")
ax[0].set_title(f"Predicted vs true (test, R2 = {r_te['r2']:.3f})"); ax[0].legend()
ax[1].hist(err, bins=70, color="tab:orange"); ax[1].axvline(0, color="k")
ax[1].set_xlabel("Prediction error ($k)"); ax[1].set_title("Error distribution on the test set")
fig.tight_layout(); fig.savefig("fig_predictions.png", dpi=130); plt.close(fig)

fig, ax = plt.subplots(figsize=(8, 4.2))
top = order[:8][::-1]
ax.barh([feat_names[i] for i in top], imp[top], color="tab:cyan")
ax.set_xlabel("Increase of test RMSE ($k) when the feature is shuffled"); ax.set_title("Permutation feature importance")
fig.tight_layout(); fig.savefig("fig_importance.png", dpi=130); plt.close(fig)
