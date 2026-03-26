"""
check_stationarity.py -- Test di stazionarita' su xi_t per i tre mercati
=========================================================================
Esegue ADF (Augmented Dickey-Fuller) e KPSS su xi_t (serie LOESS-detrended)
per verificare se la stazionarita' assunta dal framework AR(1) e' soddisfatta.

ADF  : H0 = radice unitaria (non stazionario) -> p piccolo rigetta H0
KPSS : H0 = stazionario                       -> p piccolo rigetta H0

Un processo stazionario dovrebbe avere:
  ADF  p-value < 0.05  (rigetta radice unitaria)
  KPSS p-value > 0.05  (non rigetta stazionarita')

Uso:
  py -3.11 code/validation/check_stationarity.py
"""

import os
import numpy as np
import pandas as pd
from statsmodels.tsa.stattools import adfuller, kpss

MARKETS = ['PJM', 'HH', 'WTI']


def run_adf(series, max_lags=20):
    """ADF con selezione automatica dei lag (AIC)."""
    res = adfuller(series, maxlag=max_lags, autolag='AIC', regression='c')
    return {
        'stat':   res[0],
        'pval':   res[1],
        'lags':   res[2],
        'cv1':    res[4]['1%'],
        'cv5':    res[4]['5%'],
        'cv10':   res[4]['10%'],
    }


def run_kpss(series, max_lags=20):
    """KPSS con selezione automatica dei lag."""
    import warnings
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        res = kpss(series, regression='c', nlags='auto')
    return {
        'stat':  res[0],
        'pval':  res[1],
        'lags':  res[2],
        'cv1':   res[3]['1%'],
        'cv5':   res[3]['5%'],
        'cv10':  res[3]['10%'],
    }


def main():
    os.chdir(os.path.join(os.path.dirname(__file__), '..', '..'))

    sep = '=' * 65
    print(sep)
    print('TEST DI STAZIONARITA\' SU xi_t (serie LOESS-detrended)')
    print('ADF  H0: radice unitaria   -> p<0.05 = stazionario')
    print('KPSS H0: stazionario       -> p>0.05 = stazionario')
    print(sep)

    results = {}
    for market in MARKETS:
        df  = pd.read_csv(f'dati/{market}_residuals.csv')
        xi  = df['xi'].values

        adf  = run_adf(xi)
        kpss_ = run_kpss(xi)

        results[market] = {'adf': adf, 'kpss': kpss_}

        verdict_adf  = 'STAZ.' if adf['pval']  < 0.05 else 'NON STAZ.'
        verdict_kpss = 'STAZ.' if kpss_['pval'] > 0.05 else 'NON STAZ.'
        verdict = 'OK' if verdict_adf == 'STAZ.' and verdict_kpss == 'STAZ.' else 'PROBLEMA'

        print(f'\n  {market}  (T={len(xi)})  [{verdict}]')
        print(f'  {"Test":<6}  {"Stat":>8}  {"p-val":>8}  {"Lag":>5}  '
              f'{"CV 1%":>8}  {"CV 5%":>8}  {"Esito":>10}')
        print('  ' + '-' * 58)
        print(f'  {"ADF":<6}  {adf["stat"]:8.3f}  {adf["pval"]:8.4f}  '
              f'{adf["lags"]:5d}  {adf["cv1"]:8.3f}  {adf["cv5"]:8.3f}  '
              f'{verdict_adf:>10}')
        print(f'  {"KPSS":<6}  {kpss_["stat"]:8.3f}  {kpss_["pval"]:8.4f}  '
              f'{kpss_["lags"]:5d}  {kpss_["cv1"]:8.3f}  {kpss_["cv5"]:8.3f}  '
              f'{verdict_kpss:>10}')

    # Riepilogo
    print()
    print(sep)
    print('RIEPILOGO')
    print(sep)
    print(f'  {"Mercato":<6}  {"ADF p":>8}  {"KPSS p":>8}  {"Verdetto":>12}')
    print('  ' + '-' * 40)
    for market in MARKETS:
        adf  = results[market]['adf']
        kpss_ = results[market]['kpss']
        v_adf  = adf['pval']  < 0.05
        v_kpss = kpss_['pval'] > 0.05
        if v_adf and v_kpss:
            verdict = 'Stazionario'
        elif not v_adf and not v_kpss:
            verdict = 'NON STAZ.'
        else:
            verdict = 'Incerto'
        print(f'  {market:<6}  {adf["pval"]:8.4f}  {kpss_["pval"]:8.4f}  {verdict:>12}')


if __name__ == '__main__':
    main()
