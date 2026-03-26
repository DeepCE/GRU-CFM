"""
check_ar_order.py -- Confronto AR(1) vs AR(2) per i tre mercati
================================================================
Verifica se un modello AR(2) elimina la correlazione residua
osservata nei residui AR(1), in particolare per WTI.

Per ciascun mercato:
  - Stima AR(1) e AR(2) su xi_t (serie LOESS-detrended)
  - Confronta AIC, BIC
  - Ljung-Box sui residui di entrambi i modelli
  - ACF dei residui ai lag 1, 2, 5, 10

Uso:
  py -3.11 code/validation/check_ar_order.py
"""

import os
import numpy as np
import pandas as pd
from scipy import stats
from statsmodels.regression.linear_model import OLS
from statsmodels.tools import add_constant
from statsmodels.stats.diagnostic import acorr_ljungbox

MARKETS = ['PJM', 'HH', 'WTI']
LAGS    = [1, 2, 5, 10]


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def fit_ar(xi, order):
    """
    Stima AR(p) su xi_t via OLS.
    Restituisce (alpha_hat, residuals, aic, bic).
    """
    T = len(xi)
    # Costruisce matrice di regressori
    y = xi[order:]
    X = np.column_stack([xi[order - k - 1: T - k - 1] for k in range(order)])
    X = add_constant(X)
    res = OLS(y, X).fit()
    return res.params, res.resid, res.aic, res.bic


def acf_lag(s, lag):
    return float(np.corrcoef(s[:-lag], s[lag:])[0, 1])


def ljung_box_pval(s, lags):
    res = acorr_ljungbox(s, lags=lags, return_df=True)
    return res['lb_pvalue'].values


# ---------------------------------------------------------------------------
# MAIN
# ---------------------------------------------------------------------------

def main():
    os.chdir(os.path.join(os.path.dirname(__file__), '..', '..'))

    sep = '=' * 70

    for market in MARKETS:
        df  = pd.read_csv(f'dati/{market}_residuals.csv')
        xi  = df['xi'].values
        eps_ar1 = df['epsilon'].values  # residui AR(1) gia' calcolati

        print(sep)
        print(f'{market}  (T={len(xi)})')
        print(sep)

        # --- AR(1) ---
        params1, resid1, aic1, bic1 = fit_ar(xi, order=1)
        alpha1 = 1.0 - params1[1]   # coeff AR(1) -> alpha = 1 - phi
        # nota: params[0]=intercetta, params[1]=coeff xi_{t-1}

        # --- AR(2) ---
        params2, resid2, aic2, bic2 = fit_ar(xi, order=2)
        alpha2  = 1.0 - params2[1]   # mean-reversion da lag-1 coeff
        phi2    = params2[2]          # coeff aggiuntivo lag-2

        print(f'  Modello   alpha      phi_2      AIC        BIC')
        print(f'  {"AR(1)":<8}  {alpha1:+.6f}  {"--":>8}  {aic1:10.2f}  {bic1:10.2f}')
        print(f'  {"AR(2)":<8}  {alpha2:+.6f}  {phi2:+.6f}  {aic2:10.2f}  {bic2:10.2f}')
        print(f'  Delta AIC = {aic2 - aic1:.2f}  (negativo -> AR(2) migliore)')
        print(f'  Delta BIC = {bic2 - bic1:.2f}')
        print()

        # --- ACF residui ---
        print(f'  ACF residui ai lag {LAGS}:')
        print(f'  {"Lag":<6}  {"AR(1)":>10}  {"AR(2)":>10}')
        print('  ' + '-' * 30)
        for lag in LAGS:
            a1 = acf_lag(resid1, lag)
            a2 = acf_lag(resid2, lag)
            print(f'  {lag:<6}  {a1:+10.4f}  {a2:+10.4f}')

        # --- Ljung-Box ---
        print()
        print(f'  Ljung-Box p-values (H0: non correlazione):')
        print(f'  {"Lag":<6}  {"AR(1)":>10}  {"AR(2)":>10}')
        print('  ' + '-' * 30)
        lb1 = ljung_box_pval(resid1, LAGS)
        lb2 = ljung_box_pval(resid2, LAGS)
        for i, lag in enumerate(LAGS):
            print(f'  {lag:<6}  {lb1[i]:10.4f}  {lb2[i]:10.4f}')

        print()

        # --- Skewness e kurtosi residui AR(2) ---
        skew2 = float(stats.skew(resid2))
        kurt2 = float(stats.kurtosis(resid2, fisher=False))
        skew1 = float(stats.skew(resid1))
        kurt1 = float(stats.kurtosis(resid1, fisher=False))
        print(f'  Distribuzione residui:')
        print(f'  {"":6}  {"Skew":>8}  {"Kurt (Pearson)":>15}')
        print(f'  {"AR(1)":<6}  {skew1:+8.3f}  {kurt1:15.2f}')
        print(f'  {"AR(2)":<6}  {skew2:+8.3f}  {kurt2:15.2f}')
        print()


if __name__ == '__main__':
    main()
