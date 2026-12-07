"""Step 04.4: linear regression learned BY HAND with gradient descent [Ch02][Ch03][L02].

Model    : f(x) = a1*x1 + ... + a5*x5 + b, on the 5 numeric features standardized on train,
           target Y = log(price). In the course notation X is n x (c+1) with the column of 1s LAST,
           so A = (a1, ..., a5, b).
Cost     : J(A) = S / (2n) = (1/2n) * ||XA - Y||²     (S = sum of squared residuals R_i)
Gradient : ∇J(A) = (1/n) * Xᵀ (XA - Y)
Update   : A <- A - α ∇J(A),  converges only if 0 < α < 2/L, L = largest eigenvalue of (1/n) XᵀX.

Checked against the normal equation (np.linalg.solve(XᵀX, XᵀY), L02) and sklearn LinearRegression.
Run from the repo root:  python src/models/descente_gradient.py
"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from commun import FIG_04, RES_04, Rapport, charger, enregistrer_score, evaluer, ligne
from pipeline import NUMERIQUES

out = Rapport()
X_tr, y_tr = charger("train")
X_va, y_va = charger("validation")

# same numeric treatment as the 03.5 Pipeline, fitted on train only
num = Pipeline([("imputer", SimpleImputer(strategy="median")), ("scaler", StandardScaler())]).fit(X_tr[NUMERIQUES])


def matrice(X):
    Z = num.transform(X[NUMERIQUES])
    return np.hstack([Z, np.ones((len(Z), 1))])           # column of 1s LAST, as in the course


X, Xv = matrice(X_tr), matrice(X_va)
Y, n = np.log(y_tr.to_numpy()), len(y_tr)


def J(A):
    R = X @ A - Y                                           # R = XA - Y  (= -residuals)
    return (R @ R) / (2 * n)


def descente(alpha, iterations):
    A = np.zeros(X.shape[1])
    hist = [J(A)]
    for _ in range(iterations):
        A = A - alpha * (X.T @ (X @ A - Y)) / n
        hist.append(J(A))
        if not np.isfinite(hist[-1]) or hist[-1] > 1e12:
            break
    return A, np.array(hist)


L = np.linalg.eigvalsh(X.T @ X / n).max()
out.section("04.4 Gradient descent by hand on the 5 numeric features, target log(price)")
out(f"  n = {n} training listings, c = {len(NUMERIQUES)} features + the column of 1s -> X is {X.shape[0]} x {X.shape[1]}")
out(f"  L = largest eigenvalue of (1/n) XᵀX = {L:.4f}   ->   convergence condition 0 < α < 2/L = {2 / L:.4f}")

essais = {"α = 0.1/L (too small: slow)": 0.1 / L, "α = 1/L (good)": 1 / L,
          "α = 1.9/L (just below 2/L: oscillates, converges)": 1.9 / L, "α = 2.1/L (above 2/L: DIVERGES)": 2.1 / L}
historiques = {}
for nom, a in essais.items():
    A, h = descente(a, 300)
    historiques[nom] = h
    out(f"  {nom:52} α = {a:.4f}: J after 0 / 10 / 100 / {len(h) - 1} iterations = "
        f"{h[0]:.4f} / {h[min(10, len(h) - 1)]:.4f} / {h[min(100, len(h) - 1)]:.4g} / {h[-1]:.4g}")

A_gd, h_gd = descente(1 / L, 5000)
A_ne = np.linalg.solve(X.T @ X, X.T @ Y)                    # normal equation (solve, not inv: L02)
lr = LinearRegression().fit(X[:, :-1], Y)
A_sk = np.append(lr.coef_, lr.intercept_)

out.section("Same coefficients three ways (α = 1/L, 5,000 iterations)")
out(f"  {'coefficient':28} {'gradient descent':>17} {'normal equation':>16} {'sklearn':>10}")
for nom, g, e, s in zip([f"a ({c})" for c in NUMERIQUES] + ["b (intercept, column of 1s)"], A_gd, A_ne, A_sk):
    out(f"  {nom:28} {g:17.6f} {e:16.6f} {s:10.6f}")
out(f"  max |GD - normal equation| = {np.abs(A_gd - A_ne).max():.2e},  max |normal equation - sklearn| = "
    f"{np.abs(A_ne - A_sk).max():.2e}")
out(f"  J(A_gd) = {J(A_gd):.6f}   J(A_ne) = {J(A_ne):.6f}")
assert np.allclose(A_gd, A_ne, atol=1e-6) and np.allclose(A_ne, A_sk, atol=1e-8)

out.section("Reading the coefficients (features are standardized, target is log(price))")
for c, a in zip(NUMERIQUES, A_gd):
    out(f"  +1 standard deviation of {c:22} -> price x {np.exp(a):.3f} ({np.exp(a) - 1:+.1%}), the others fixed")
out(f"  intercept b = {A_gd[-1]:.4f} -> exp(b) = {np.exp(A_gd[-1]):,.0f} TND, the predicted price of an 'average' car")

out.section("Its performance, back in TND (5 numeric features only, no brand: a simple reference)")
m_tr = evaluer(y_tr, np.exp(X @ A_gd))
m_va = evaluer(y_va, np.exp(Xv @ A_gd))
out(ligne("Linear GD by hand, 5 numeric [train]", m_tr))
out(ligne("Linear GD by hand, 5 numeric [VALIDATION]", m_va))
enregistrer_score("Linéaire GD à la main (5 num.)", "04.4", m_va, m_tr)
out.ecrire(RES_04 / "04.4-descente-gradient.txt")

# ------------------------------------------------------------------ figures
fig, ax = plt.subplots(1, 2, figsize=(11, 4))
for (nom, h), c in zip(historiques.items(), ["#999999", "#2a6f97", "#e07a1f", "#c0392b"]):
    if "DIVERGES" in nom:
        ax[1].semilogy(h, color=c, label=nom)
    else:
        ax[0].plot(h[:100], color=c, label=nom)
ax[0].axhline(J(A_ne), color="k", ls=":", lw=1, label="minimum (normal equation)")
ax[0].set(title="Cost J = S/(2n) per iteration (converging cases)", xlabel="iteration", ylabel="J")
ax[0].set_ylim(J(A_ne) * 0.95, historiques["α = 1/L (good)"][0] * 1.05)
ax[0].legend(fontsize=7)
ax[1].set(title=f"α = 2.1/L > 2/L: J explodes", xlabel="iteration", ylabel="J (log scale)")
ax[1].legend(fontsize=7)
fig.tight_layout()
fig.savefig(FIG_04 / "04.4_descente_gradient_cout.png", dpi=120)
print("written: reports/figures/04.4_descente_gradient_cout.png")
