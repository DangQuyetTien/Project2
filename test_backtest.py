
import pandas as pd
import numpy as np
import scipy.stats as stats
from scipy.optimize import minimize
import os

# --- CÁC THAM SỐ TOÀN CỤC ---
DT = 1 / 252       # Bước thời gian (1 ngày giao dịch)
N_SIM = 50000      # Số lần mô phỏng Monte Carlo
CONF_LEVEL = 0.99  # Mức tin cậy 99%

# --- Copy Function Definitions ---

def load_data_csv(filename):
    try:
        df = pd.read_csv(filename)
        if 'Ngày' in df.columns:
            df['Ngày'] = pd.to_datetime(df['Ngày'], format='%d/%m/%Y')
        df = df.sort_values('Ngày').reset_index(drop=True)
        col_price = 'Lần cuối' if 'Lần cuối' in df.columns else df.columns[-1]
        if df[col_price].dtype == object:
            df['Close'] = df[col_price].astype(str).str.replace(',', '').astype(float)
        else:
            df['Close'] = df[col_price]
        prices = df['Close'].values
        dates = df['Ngày'].values
        log_returns = np.log(prices[1:] / prices[:-1])
        return prices, log_returns, dates
    except Exception as e:
        print(f"Error loading {filename}: {e}")
        return None, None, None

def estimate_gaussian(returns):
    m = np.mean(returns)
    s = np.std(returns)
    return m, s

def merton_pdf(x, mu, sigma, lam, mu_j, sigma_j, dt=DT, n_max=20):
    density = 0
    sigma2 = sigma**2
    sigma_j2 = sigma_j**2
    for n in range(n_max):
        weight = np.exp(-lam * dt) * ((lam * dt)**n) / np.math.factorial(n)
        mu_n = mu * dt + n * mu_j
        var_n = sigma2 * dt + n * sigma_j2
        sigma_n = np.sqrt(var_n)
        pdf_n = stats.norm.pdf(x, loc=mu_n, scale=sigma_n)
        density += weight * pdf_n
    return density

def neg_log_likelihood_merton(params, returns, dt=DT):
    mu, sigma, lam, mu_j, sigma_j = params
    if sigma <= 0 or lam <= 0 or sigma_j <= 0:
        return 1e10
    pdf_vals = merton_pdf(returns, mu, sigma, lam, mu_j, sigma_j, dt)
    pdf_vals = np.maximum(pdf_vals, 1e-10)
    return -np.sum(np.log(pdf_vals))

def estimate_merton(returns, gaussian_m, gaussian_s):
    # Same init as notebook
    init_mu = gaussian_m / DT
    init_sigma = gaussian_s / np.sqrt(DT) * 0.8 
    init_params = [init_mu, init_sigma, 10.0, -0.01, 0.02] 
    bounds = [(None, None), (1e-4, None), (1e-4, 200), (None, None), (1e-4, None)]
    
    # print("Running Merton optimization...")
    result = minimize(
        neg_log_likelihood_merton, 
        init_params, 
        args=(returns,), 
        method='L-BFGS-B', 
        bounds=bounds
    )
    return result.x

def calculate_var_return_threshold(params, model_type, n_sims=N_SIM, alpha=0.01):
    np.random.seed(42) # Consistent seed
    
    if model_type == 'Gaussian':
        m, s = params
        r_sim = np.random.normal(m, s, n_sims)
        
    elif model_type == 'Merton':
        mu, sigma, lam, mu_j, sigma_j = params
        diffusion = np.random.normal(mu * DT, sigma * np.sqrt(DT), n_sims)
        n_jumps = np.random.poisson(lam * DT, n_sims)
        jumps = np.zeros(n_sims)
        
        if np.any(n_jumps > 0):
            max_jumps = np.max(n_jumps)
            for i in range(1, max_jumps + 1):
                j_i = np.random.normal(mu_j, sigma_j, n_sims)
                jumps += np.where(n_jumps >= i, j_i, 0)
        
        r_sim = diffusion + jumps
        
    # We want the 1% quantile of returns (worst returns)
    # alpha = 0.01
    var_ret = np.percentile(r_sim, alpha * 100)
    return var_ret

# --- Backtest Logic ---

def backtest_analysis():
    assets = [
        ("VN-Index", "c:/Users/admin/Desktop/Hust/Project2/vnindex.csv"),
        ("VIC", "c:/Users/admin/Desktop/Hust/Project2/vic.csv")
    ]
    
    results = []

    print(f"Backtesting with N=746 days, Alpha=0.01 (99% Conf)")
    
    for name, filepath in assets:
        # Load
        prices, rets, dates = load_data_csv(filepath)
        N = len(rets)
        
        # Estimate
        m_g, s_g = estimate_gaussian(rets)
        merton_params = estimate_merton(rets, m_g, s_g)
        
        # Gaussian VaR Return
        var_ret_g = calculate_var_return_threshold((m_g, s_g), 'Gaussian', alpha=1-CONF_LEVEL)
        
        # Merton VaR Return
        var_ret_m = calculate_var_return_threshold(merton_params, 'Merton', alpha=1-CONF_LEVEL)
        
        # Count Violations
        viol_g = np.sum(rets < var_ret_g)
        viol_m = np.sum(rets < var_ret_m)
        
        # Determine Zone
        def get_zone(v, n=746):
            if v <= 11: return "Green"
            elif v <= 19: return "Yellow"
            else: return "Red"
            
        rate_g = (viol_g / N) * 100
        rate_m = (viol_m / N) * 100
        
        results.append({
            "Asset": name,
            "Model": "Gaussian",
            "Violations": viol_g,
            "Rate": rate_g,
            "Zone": get_zone(viol_g)
        })
        results.append({
            "Asset": name,
            "Model": "Merton",
            "Violations": viol_m,
            "Rate": rate_m,
            "Zone": get_zone(viol_m)
        })

    # Print Table
    print(f"{'Asset':<10} | {'Model':<10} | {'Violations':<10} | {'Rate':<10} | {'Zone'}")
    print("-" * 75)
    for r in results:
        print(f"{r['Asset']:<10} | {r['Model']:<10} | {r['Violations']:<10} | {r['Rate']:.2f}%     | {r['Zone']}")

if __name__ == "__main__":
    backtest_analysis()
