# -*- coding: utf-8 -*-
"""
Created on Tue Dec  3 20:11:32 2024

@author: EliasKing
"""


import numpy as np
from numpy.linalg import inv
import psutil # optional (zum Messen der RAM-Nutzung)
from scipy.stats import norm
        

# single stock option
S0 = [90.]                                    # initial price
sigma = .15                                   # (vector of) volatility (/ies)
r = 0.03                                      # rate under risk-free measure
q = 0                                         # (vector of) dividend yield(s)
T = 1                                         # time to maturity
I = 2**3                                      # number of time steps
dt = T/I                                      # time inkrement
K = 100.                                      # strike prices
lil_rho = 0                                   # correlation coefficient
rho = np.eye(1)*(1-lil_rho) + lil_rho         # correlation matrix
N = 50000                                     # number of paths
dis = np.exp(-r*dt)                           # discount factor
num_assets = 1                                # number of underlyings
M = 2                                         # basis for MLMC timesteps
batch_size = 10000000


# basket option
S0 = [100.,100.,100.,100.]                    # initial price
sigma = .4                                    # (vector of) volatility (/ies)
r = 0                                         # rate under risk-free measure
q = 0                                         # (vector of) dividend yield(s)
T = 5                                         # time to maturity
I = 10                                        # number of time steps
dt = T/I                                      # time inkrement
K = 100.                                      # strike prices
lil_rho = 0.5                                 # correlation coefficient
rho = np.eye(4)*(1-lil_rho) + lil_rho         # correlation matrix
N = 50000                                     # number of paths
dis = np.exp(-r*dt)                           # discount factor
num_assets = 4                                # number of underlyings
M = 2                                         # basis for MLMC timesteps
batch_size = 10000000


def black_scholes_put(S0, K, T, r, q, sigma):
    d1 = (np.log(S0 / K) + (r - q + 0.5 * sigma**2) * T) / (sigma * np.sqrt(T))
    d2 = d1 - sigma * np.sqrt(T)
    return K * np.exp(-r * T) * norm.cdf(-d2) - S0 * np.exp(-q * T) * norm.cdf(-d1)

def qr(betas_init, Ps_init, bs_init, rls_type, X, Y, **kwargs):
    Q, R = np.linalg.qr(X)
    beta = np.linalg.solve(R, np.dot(Q.T, Y))
    h = np.sum(Q**2, axis=1)
    P = inv(R) @ inv(R.T)
    Ps_init.append(P)    
    if rls_type==None or rls_type==full_inverse_kalman_wb:
        b = X.T @ Y
        bs_init.append(b)
    if rls_type==None or rls_type==full_inverse_kalman_wbeta:
        betas_init.append(beta)
    return beta, h, betas_init, Ps_init, bs_init

def inherit_beta(betas, i, I, **kwargs):
    return betas[abs(i-I)], None, None, None, None

def normal(betas_init, Ps_init, bs_init, rls_type, X, Y, **kwargs):
    P = inv(X.T @ X + 1e-6*np.eye(X.shape[1]))
    beta = P @ X.T @ Y
    h = np.einsum('ij,jk,ik->i', X, P, X)
    if rls_type==None or rls_type==full_inverse_kalman_wb:
        b = X.T @ Y
        bs_init.append(b)
    if rls_type==None or rls_type==full_inverse_kalman_wbeta:
        betas_init.append(beta)
    return beta, h, betas_init, Ps_init, bs_init

def rls(betas, Ps, bs, betas_init, Ps_init, bs_init, rls_type, X, Y, i, I):
    beta, P, betas_init, bs_init = rls_type(betas, Ps, bs, betas_init, bs_init, X, Y, i, I)
    h = np.einsum('ij,jk,ik->i', X, P, X)
    Ps_init.append(P)
    return beta, h, betas_init, Ps_init, bs_init
    
def single_kalman(betas, Ps, bs, betas_init, bs_init, X, Y, i, I):
    beta = betas[abs(i-I)]
    P = Ps[abs(i-I)]
    for j in range(X.shape[0]):
        Px = P @ X[j]
        K_j = Px/(1 + X[j] @ Px)
        beta += K_j * (Y[j]-X[j] @ beta)
        P -= np.outer(Px, Px)/(1 + X[j] @ Px)
    betas_init.append(beta)
    return beta, P, betas_init, bs_init
        
def full_inverse_kalman_wbeta(betas, Ps, bs, betas_init, bs_init, X, Y, i, I):
    beta = betas[abs(i-I)]
    P = Ps[abs(i-I)]
    
    #middle = inv(np.eye(X.shape[0]) + X @ P @ X.T)
    #P -= P @ X.T @ middle @ X @ P
    P = inv(inv(P) + X.T@X)
    residual = Y - X @ beta
    beta += P @ X.T @ residual
    betas_init.append(beta)
    return beta, P, betas_init, bs_init
    
def full_inverse_kalman_wb(betas, Ps, bs, betas_init, bs_init, X, Y, i, I):
    b = bs[abs(i-I)]
    P = Ps[abs(i-I)]
    
    #middle = inv(np.eye(X.shape[0]) + X @ P @ X.T)
    #P -= P @ X.T @ middle @ X @ P
    P = inv(inv(P) + X.T@X)
    b += X.T @ Y
    beta = P @ b
    bs_init.append(b)
    return beta, P, betas_init, bs_init


def backwards_pricing_dis_included(S, N, I, dis, func_X, func_payoff, mode=qr, algo='LSM', rls_type=None, Ps=None, betas=None, bs=None, cv=False):
    if (I == 0) | (I == mlmc.M**(mlmc.start_L-1)):
        backwards_pricing_dis_included.Ps = []
        backwards_pricing_dis_included.betas = []
        backwards_pricing_dis_included.bs = []
        return 0
    cashflows = np.zeros((N, I+1))
    payoffs = func_payoff(S)    
    cashflows[:,-1] = payoffs[:,-1]
    
    betas_init=[]
    Ps_init=[]
    bs_init=[]

    for i in range(I, 1, -1):
        
        X = func_X(i-1, payoffs, S)
        Y = dis * cashflows[:,i]
        
        beta, h, betas_init, Ps_init, bs_init = mode(betas=betas, Ps=Ps, bs=bs, betas_init=betas_init, Ps_init=Ps_init, bs_init=bs_init, rls_type=rls_type, X=X, Y=Y, i=i, I=I)
                
        C_LSM = (beta * func_X(i-1, payoffs, S)).sum(axis=1)
        
        if(algo=='LOOLSM'):
            threshold = 1 - 1e-9
            h_safe = np.where(h > threshold, threshold, h)
            C_LOO = C_LSM - (h*(Y-C_LSM))/(np.ones(shape=(N))-h_safe)
            cashflows[:,i-1] = np.where(payoffs[:,i-1] > C_LOO, np.where(payoffs[:,i-1] > 0, payoffs[:,i-1], dis*cashflows[:,i]), dis*cashflows[:,i])
        elif(algo=='LSM'):
            cashflows[:,i-1] = np.where(payoffs[:,i-1] > C_LSM, np.where(payoffs[:,i-1] > 0, payoffs[:,i-1], dis*cashflows[:,i]), dis*cashflows[:,i])
            
    backwards_pricing_dis_included.Ps = Ps_init
    backwards_pricing_dis_included.betas = betas_init
    backwards_pricing_dis_included.bs = bs_init
    
    Y_0=(cashflows[:,1]*dis)
    if cv:
        euro = np.exp(-r*T)*payoffs[:,-1]
        Eeuro = black_scholes_put(S0[0], K, T, r, q, sigma)
        covar = np.cov(Y_0, euro, ddof=1)[0, 1]
        var = np.var(euro, ddof=1)
        nu = covar / var
        Y_0 -= nu*(euro-Eeuro)
    
    return Y_0#.mean()


def basket_X(i, payoffs, S):
    return np.c_[np.ones((S.shape[2],)), payoffs[:,i], S[0,i], S[1,i], S[2,i], S[3,i], (S[0,i]**2), (S[1,i]**2), (S[2,i]**2), (S[3,i]**2), S[0,i]*S[1,i], S[0,i]*S[2,i], S[0,i]*S[3,i], S[1,i]*S[2,i], S[1,i]*S[3,i], S[2,i]*S[3,i]]

def single_stock_X(i, payoffs, S):
    return np.c_[np.ones((S.shape[2],)), payoffs[:,i], S[0,i], S[0,i]**2, S[0,i]**3]

def legendre_X(i, payoffs, S):
    S_min = 0.0
    S_max = 3*K
    S_scaled = 2 * (S - S_min) / (S_max - S_min) - 1
    return np.c_[np.ones((S_scaled.shape[2],)), S_scaled[0,i], 0.5 * (3 * S_scaled[0,i]**2 - 1), 0.5 * (5 * S_scaled[0,i]**3 - 3 * S_scaled[0,i])]

def single_stock_payoff(S):
    return np.maximum(K-S.reshape(S.shape[1],S.shape[2]), 0.).T

def basket_payoff(S):
    return np.maximum(S.mean(axis=0)-K, 0.).T


def paths_exact_corr(N, I, dt, S0, num_assets, av=False):
    n = N//2 if av else N
    Z = np.random.standard_normal((num_assets, I, n))
    uncorr = np.concatenate((Z,-Z), axis=2) if av else Z
    L = np.linalg.cholesky(rho)
    W = np.einsum('ij,jkn->ikn', L, uncorr)
    returns = np.exp(np.cumsum((r-q - 0.5*(sigma**2))*dt + sigma*np.sqrt(dt)*W, axis=1))
    paths_exact_corr.S = np.array(S0).reshape(len(np.array(S0)), 1, 1) * np.concatenate((np.ones((num_assets, 1, N)), returns), axis=1)
    return paths_exact_corr.S

# Giles' antithetic variate
def paths_multi_assets(T, r, q, sigma, N, I, M, S0, rho, num_assets, return_coarser_level=True, av=False):
    N = int(N)
    I = int(I)
    if not type(S0) is list:
        print('All (even just one) start values S0 have to be passed as a list.')
        raise ValueError
    if len(S0)!=num_assets or num_assets!=rho.shape[0] or rho.shape[0]!=rho.shape[1]:
        print('num_assets, length of S0 (list) and dimensions of rho must be equal')
        raise ValueError
    if I!=1 and int(I/M)!=I/M and return_coarser_level: # 1 because of l==0
        print('\n I/M is not an integer, probably wrong value of M \n')
        raise ValueError
    
    dt = T / I
    Z = np.random.standard_normal((num_assets, I, N))
    L = np.linalg.cholesky(rho)
    W = np.sqrt(dt) * np.einsum('ij,jkn->ikn', L, Z)
    
    drift = (r-q) * dt
    diffusion = sigma * W
    returns = np.cumprod(1 + drift + diffusion, axis=1)
    paths = np.array(S0).reshape(len(np.array(S0)), 1, 1) * np.concatenate((np.ones((num_assets, 1, N)), returns), axis=1)
    if return_coarser_level:
        if dt != T:
            W_reshaped = np.transpose(W, (0, 2, 1)).reshape(num_assets, N, I//M, M)
            W_grouped = W_reshaped.sum(axis=3)
            W_grouped = np.transpose(W_grouped, (0, 2, 1))
            dt_c = T / (I/M)
            returns_c = np.cumprod(1 + (r-q) * dt_c + sigma * W_grouped, axis=1)
            paths_c = np.array(S0).reshape(len(np.array(S0)), 1, 1) * np.concatenate((np.ones((num_assets, 1, N)), returns_c), axis=1)
            if av:
                Z_anti = Z.copy()    
                grouped_Z = Z_anti.reshape(num_assets, I // M, M, N)
                Z_anti_grouped = grouped_Z[:, :, ::-1, :]
                Z_anti = Z_anti_grouped.reshape(num_assets, I, N)
                W_anti = np.sqrt(dt) * np.einsum('ij,jkn->ikn', L, Z_anti)
                
                returns_anti = np.cumprod(1 + drift + sigma*W_anti, axis=1)
                paths_anti = np.array(S0).reshape(len(np.array(S0)), 1, 1) * np.concatenate((np.ones((num_assets, 1, N)), returns_anti), axis=1)
                return paths, paths_c, paths_anti
            return paths, paths_c, []
        return paths, None, None
    return paths

def paths_multi_assets_milstein(T, r, q, sigma, N, I, M, S0, rho, num_assets, return_coarser_level=True, av=False):
    N = int(N)
    I = int(I)
    if not type(S0) is list:
        print('All (even just one) start values S0 have to be passed as a list.')
        raise ValueError
    if len(S0)!=num_assets or num_assets!=rho.shape[0] or rho.shape[0]!=rho.shape[1]:
        print('num_assets, length of S0 (list) and dimensions of rho must be equal')
        raise ValueError
    if I!=1 and int(I/M)!=I/M and return_coarser_level: # 1 because of l==0
        print('\n I/M is not an integer, probably wrong value of M \n')
        raise ValueError
    
    dt = T / I
    Z = np.random.standard_normal((num_assets, I, N))
    L = np.linalg.cholesky(rho)
    W = np.sqrt(dt) * np.einsum('ij,jkn->ikn', L, Z)
    
    drift = (r-q) * dt
    milstein_correction = 0.5 * (sigma**2) * (W**2 - dt)
    diffusion = sigma * W + milstein_correction
    returns = np.cumprod(1 + drift + diffusion, axis=1)
    paths = np.array(S0).reshape(len(np.array(S0)), 1, 1) * np.concatenate((np.ones((num_assets, 1, N)), returns), axis=1)
    if return_coarser_level:
        if dt != T:
            W_reshaped = np.transpose(W, (0, 2, 1)).reshape(num_assets, N, I//M, M)
            W_grouped = W_reshaped.sum(axis=3)
            W_grouped = np.transpose(W_grouped, (0, 2, 1))
            dt_c = T / (I/M)
            returns_c = np.cumprod(1 + (r-q) * dt_c + sigma * W_grouped + 0.5 * (sigma**2) * (W_grouped**2 - dt_c), axis=1)
            paths_c = np.array(S0).reshape(len(np.array(S0)), 1, 1) * np.concatenate((np.ones((num_assets, 1, N)), returns_c), axis=1)
            if av:
                Z_anti = Z.copy()    
                grouped_Z = Z_anti.reshape(num_assets, I // M, M, N)
                Z_anti_grouped = grouped_Z[:, :, ::-1, :]
                Z_anti = Z_anti_grouped.reshape(num_assets, I, N)
                W_anti = np.sqrt(dt) * np.einsum('ij,jkn->ikn', L, Z_anti)
                
                returns_anti = np.cumprod(1 + drift + sigma*W_anti+ 0.5 * (sigma**2) * (W_anti**2 - dt), axis=1)
                paths_anti = np.array(S0).reshape(len(np.array(S0)), 1, 1) * np.concatenate((np.ones((num_assets, 1, N)), returns_anti), axis=1)

                return paths, paths_c, paths_anti
            return paths, paths_c, []
        return paths, None, None
    return paths


def rls_batch_pricing(T, r, q, sigma, m, M, l, S0, rho, num_assets, func_X, func_payoff, recycle_beta, mode, algo, cv, av, rls_type, betas_coarse=None, betas_fine=None, Ps_coarse=None, Ps_fine=None, bs_coarse=None, bs_fine=None):
    
    S, S_c, S_anti = paths_multi_assets(T, r, q, sigma, m, M**l, M, S0, rho, num_assets, av=av)
    prices_l = backwards_pricing_dis_included(S, m, int(M**l), np.exp(-r*(T/M**l)), func_X, func_payoff, mode, algo, rls_type, Ps_fine, betas_fine, bs_fine, cv=(cv & (l>0)))
    Ps_fine = backwards_pricing_dis_included.Ps
    betas_fine = backwards_pricing_dis_included.betas
    bs_fine = backwards_pricing_dis_included.bs
    if recycle_beta & (l>mlmc.start_L):
        prices_lminus1 = backwards_pricing_dis_included(S_c, m, int(M**(l-1)), np.exp(-r*(T/M**(l-1))), func_X, func_payoff, inherit_beta, 'LSM', rls_type, Ps_coarse, betas_coarse, bs_coarse, cv=cv)
    else:
        prices_lminus1 = backwards_pricing_dis_included(S_c, m, int(M**(l-1)), np.exp(-r*(T/M**(l-1))), func_X, func_payoff, mode, algo, rls_type, Ps_coarse, betas_coarse, bs_coarse, cv=cv)
    Ps_coarse = backwards_pricing_dis_included.Ps
    betas_coarse = backwards_pricing_dis_included.betas
    bs_coarse = backwards_pricing_dis_included.bs
    
    
    if av & (l>mlmc.start_L):
        if rls_type==None:
            prices_l_anti = backwards_pricing_dis_included(S_anti, m, int(M**l), np.exp(-r*(T/M**l)), func_X, func_payoff, mode, algo, rls_type, cv=(cv & (l>0)))
            mlmc.data_anti.append([backwards_pricing_dis_included.Ps, backwards_pricing_dis_included.betas, backwards_pricing_dis_included.bs])
        else:
            prices_l_anti = backwards_pricing_dis_included(S_anti, m, int(M**l), np.exp(-r*(T/M**l)), func_X, func_payoff, mode, algo, rls_type, Ps=mlmc.data_anti[l][0], betas=mlmc.data_anti[l][1], bs=mlmc.data_anti[l][2], cv=(cv & (l>0)))
            mlmc.data_anti[l] = [backwards_pricing_dis_included.Ps, backwards_pricing_dis_included.betas, backwards_pricing_dis_included.bs]
    else:
        prices_l_anti= prices_l.copy()
        
    prices = 0.5*(prices_l+prices_l_anti) - prices_lminus1
    if recycle_beta:
        return prices, betas_fine, betas_fine, [], Ps_fine, [], bs_fine
    else:
        return prices, betas_coarse, betas_fine, Ps_coarse, Ps_fine, bs_coarse, bs_fine

def mean_batch_pricing(T, r, q, sigma, m, M, l, S0, rho, num_assets, func_X, func_payoff, recycle_beta, mode, algo, cv, av, rls_type, betas_coarse, *args):
    S, S_c, S_anti = paths_multi_assets(T, r, q, sigma, m, M**l, M, S0, rho, num_assets, av=av)
    prices_l = backwards_pricing_dis_included(S, m, int(M**l), np.exp(-r*(T/M**l)), func_X, func_payoff, mode, algo, cv=(cv & (l>0)))
    
    betas = backwards_pricing_dis_included.betas
    if recycle_beta & (l>mlmc.start_L):
        prices_lminus1 = backwards_pricing_dis_included(S_c, m, int(M**(l-1)), np.exp(-r*(T/M**(l-1))), func_X, func_payoff, inherit_beta, 'LSM', betas=list(betas_coarse), cv=cv)
    else:
        prices_lminus1 = backwards_pricing_dis_included(S_c, m, int(M**(l-1)), np.exp(-r*(T/M**(l-1))), func_X, func_payoff, mode, algo, cv=cv)
    if av & (l>mlmc.start_L):
        prices_l_anti = backwards_pricing_dis_included(S_anti, m, int(M**l), np.exp(-r*(T/M**l)), func_X, func_payoff, mode, algo, cv=(cv & (l>0)))
    else:
        prices_l_anti= prices_l.copy()
    
    prices = 0.5*(prices_l+prices_l_anti) - prices_lminus1
    return prices, betas, np.nan, np.nan, np.nan, np.nan, np.nan



def level_pricing(T, r, q, sigma, m, M, l, S0, rho, num_assets, batch_size, func_X, func_payoff, func_batch_pricing, recycle_beta, mode, algo, cv, av, Ps_fine=None, Ps_coarse=None, betas_fine=None, betas_coarse=None, bs_fine=None, bs_coarse=None, rls_type=None):
    batch_betas = []
    if (rls_type==None) & (func_batch_pricing==rls_batch_pricing):
               
        prices, betas_coarse, betas_fine, Ps_coarse, Ps_fine, bs_coarse, bs_fine = func_batch_pricing(T, r, q, sigma, m, M, l, S0, rho, num_assets, func_X, func_payoff, recycle_beta, mode, algo, cv, av, rls_type, betas_fine=None, betas_coarse=betas_coarse, Ps_fine=None, Ps_coarse=None, bs_fine=None, bs_coarse=None)
        level_pricing.info_lists_fine = [Ps_fine, betas_fine, bs_fine]
        level_pricing.info_lists_coarse = [Ps_coarse, betas_coarse, bs_coarse]
        
        return prices.mean(), (prices**2).mean()
    
    sum_prices = 0
    sum_prices_squared = 0
    overhead = m % batch_size
    
    if func_batch_pricing==rls_batch_pricing:
        mode = rls
    
    for i in range(int((m-overhead)/batch_size)):
        
        prices, betas, betas_fine, Ps_coarse, Ps_fine, bs_coarse, bs_fine = func_batch_pricing(T, r, q, sigma, batch_size, M, l, S0, rho, num_assets, func_X, func_payoff, recycle_beta, mode, algo, cv, av, rls_type, betas_coarse, betas_fine, Ps_coarse, Ps_fine, bs_coarse, bs_fine)
        if recycle_beta:
            batch_betas.append(betas)
        else:
            betas_coarse = betas
        sum_prices += prices.sum()
        sum_prices_squared += (prices**2).sum()
    
    
    prices, betas, betas_fine, Ps_coarse, Ps_fine, bs_coarse, bs_fine = func_batch_pricing(T, r, q, sigma, overhead, M, l, S0, rho, num_assets, func_X, func_payoff, recycle_beta, mode, algo, cv, av, rls_type, betas_coarse, betas_fine, Ps_coarse, Ps_fine, bs_coarse, bs_fine)
    
    if recycle_beta:
        if func_batch_pricing==mean_batch_pricing:
            batch_betas.append(betas)
            betas_coarse = np.array(batch_betas).mean(axis=0)
        else:
            betas_coarse = betas_fine.copy()
    else:
        betas_coarse = betas
    
    sum_prices += prices.sum()
    sum_prices_squared += (prices**2).sum()
    
    
    level_pricing.info_lists_fine = [Ps_fine, betas_fine, bs_fine]
    level_pricing.info_lists_coarse = [Ps_coarse, betas_coarse, bs_coarse]
    
    print(f'          batch {int((m-overhead)/batch_size)+1}/{int((m-overhead)/batch_size)+1} done')
    
    return sum_prices/m, sum_prices_squared/m



def full_ls(T, r, q, sigma, m, m_new, M, l, S0, rho, num_assets, batch_size, func_X, func_payoff, recycle_beta, mode, algo, cv, av, *args):
    
    if m_new==None:
        
        S, S_c, S_anti = paths_multi_assets(T, r, q, sigma, m, int(M**l), M, S0, rho, num_assets, av=av)
        prices_l = backwards_pricing_dis_included(S, m, int(M**l), np.exp(-r*(T/M**l)), func_X, func_payoff, mode, algo, cv=(cv & (l>0)))
        if recycle_beta:
            mlmc.recycled_betas.append(backwards_pricing_dis_included.betas)
        if recycle_beta & (l>mlmc.start_L):
            prices_lminus1 = backwards_pricing_dis_included(S_c, m, int(M**(l-1)), np.exp(-r*(T/M**(l-1))), func_X, func_payoff, inherit_beta, 'LSM', betas=mlmc.recycled_betas[l-1], cv=cv)
        else:
            prices_lminus1 = backwards_pricing_dis_included(S_c, m, int(M**(l-1)), np.exp(-r*(T/M**(l-1))), func_X, func_payoff, mode, algo, cv=cv)
        if av & (l>mlmc.start_L):
            prices_l_anti = backwards_pricing_dis_included(S_anti, m, int(M**l), np.exp(-r*(T/M**l)), func_X, func_payoff, mode, algo, cv=(cv & (l>0)))
        else:
            prices_l_anti = prices_l.copy()
        
        prices = 0.5*(prices_l+prices_l_anti) - prices_lminus1
        mean_x = prices.mean()
        mean_squared_x = (prices**2).mean()
        
        mlmc.data_fine.append(S)
        mlmc.data_coarse.append(S_c)
        mlmc.data_anti.append(S_anti)
   
    else:
        S_new, S_c_new, S_anti_new = paths_multi_assets(T, r, q, sigma, int(m_new - m), int(M**l), M, S0, rho, num_assets, av=av)

        mlmc.data_fine[l] = np.concatenate((mlmc.data_fine[l], S_new), axis=2)
        if l>mlmc.start_L:
            mlmc.data_coarse[l] = np.concatenate((mlmc.data_coarse[l], S_c_new), axis=2)
            if av:
                mlmc.data_anti[l] = np.concatenate((mlmc.data_anti[l], S_anti_new), axis=2)
        
        prices_l = backwards_pricing_dis_included(mlmc.data_fine[l], int(m_new), int(M**l), np.exp(-r*(T/M**l)), func_X, func_payoff, mode, algo, cv=(cv & (l>0)))
        if recycle_beta:
            mlmc.recycled_betas[l] = backwards_pricing_dis_included.betas
        if recycle_beta & (l>mlmc.start_L):
            prices_lminus1 = backwards_pricing_dis_included(mlmc.data_coarse[l], int(m_new), int(M**(l-1)), np.exp(-r*(T/M**(l-1))), func_X, func_payoff, inherit_beta, 'LSM', betas=mlmc.recycled_betas[l-1], cv=cv)
        else:
            prices_lminus1 = backwards_pricing_dis_included(mlmc.data_coarse[l], int(m_new), int(M**(l-1)), np.exp(-r*(T/M**(l-1))), func_X, func_payoff, mode, algo, cv=cv)
        if av & (l>mlmc.start_L):
            prices_l_anti = backwards_pricing_dis_included(mlmc.data_anti[l], int(m_new), int(M**l), np.exp(-r*(T/M**l)), func_X, func_payoff, mode, algo, cv=(cv & (l>0)))
        else:
            prices_l_anti = prices_l.copy()
        
        prices = 0.5*(prices_l+prices_l_anti) - prices_lminus1
  
        mean_x = prices.mean()
        mean_squared_x = (prices**2).mean()


    return mean_x, mean_squared_x
    
    
    
    
def batch_ls(T, r, q, sigma, m, m_new, M, l, S0, rho, num_assets, batch_size, func_X, func_payoff, recycle_beta, mode, algo, cv, av, func_batch_pricing, rls_type=None):
    
    if m_new==None:
        
        if recycle_beta & (l>mlmc.start_L):
            betas = mlmc.data_coarse[l-1][1]
        else:
            betas = None
        
        X, X2 = level_pricing(T, r, q, sigma, m, M, l, S0, rho, num_assets, batch_size, func_X, func_payoff, func_batch_pricing, recycle_beta, mode, algo, cv, av, betas_coarse=betas)
        mlmc.data_fine.append(level_pricing.info_lists_fine)
        mlmc.data_coarse.append(level_pricing.info_lists_coarse)

    else:
        mean_x, mean_squared_x = level_pricing(T, r, q, sigma, int(m_new - m), M, l, S0, rho, num_assets, batch_size, func_X, func_payoff, func_batch_pricing, recycle_beta, mode, algo, cv, av, Ps_fine=mlmc.data_fine[l][0], Ps_coarse=mlmc.data_coarse[l][0], betas_fine=mlmc.data_fine[l][1], betas_coarse=mlmc.data_coarse[max(l-int(recycle_beta), mlmc.start_L)][1], bs_fine=mlmc.data_fine[l][2], bs_coarse=mlmc.data_coarse[l][2], rls_type=rls_type)
        mlmc.data_fine[l] = level_pricing.info_lists_fine
        mlmc.data_coarse[l] = level_pricing.info_lists_coarse

        X = mlmc.X[l]*(m/m_new) + mean_x*(int(m_new - m)/m_new)
        X2 = mlmc.X2[l]*(m/m_new) + mean_squared_x*(int(m_new - m)/m_new)
                
    return X, X2



def mlmc(T, r, q, sigma, M, eps, S0, rho, num_assets, batch_size, func_X, func_payoff, func_ls, recycle_beta=False, func_batch_pricing=None, rls_type=None, mode=qr, algo='LSM', cv=False, av=False, min_L=2, max_L=10, start_L=0):
    
    if recycle_beta & (algo=='LOOLSM'):
        print('Note that LOO-modification is not implemented for recycling beta, because reusing beta already eliminates self-influence of regressed paths. h is not inherited. Setting "algo" to "LOOLSM" will lead to computing all other prices with the LOO-modification.')
    
    batch_size_init = batch_size
    mlmc.resident_memory = []
    mlmc.L = start_L
    mlmc.start_L = start_L
    mlmc.M = M                  # M aus I=M**l
    tau = np.empty(max_L)       # Schrittweite kappa
    mlmc.m = np.empty(max_L)    # Anzahl der Pfade
    Var = np.empty(max_L)       # Varianzen
    m_new = []                  # neue optimale Anzahl der Pfade
    mlmc.X = np.empty(max_L)    # Erwartungswerte der Differenzen
    mlmc.X2 = np.empty(max_L)   # Varianzen der Differenzen
    Y_L = 100
    Y_L_1 = 100
    
    mlmc.data_fine = [None for i in range(start_L)]
    mlmc.data_coarse = [None for i in range(start_L)]
    mlmc.recycled_betas = [None for i in range(start_L)]
    mlmc.data_anti = [None for i in range(start_L+int(av & (func_ls==batch_ls) & (func_batch_pricing==rls_batch_pricing)))]
    
    while ((mlmc.L<min_L) or (np.maximum(abs(Y_L), abs(Y_L_1)/M) >= (M-1)*eps/np.sqrt(2))) and (mlmc.L<max_L):
        
        tau[mlmc.L] = T/M**mlmc.L
        mlmc.m[mlmc.L] = 10**4
        batch_size = int((batch_size_init/(M**mlmc.L))//2 * 2) if batch_size_init*(M**mlmc.L) > 200000000 else batch_size_init
            
        mean_x, mean_squared_x = func_ls(T, r, q, sigma, int(mlmc.m[mlmc.L]), None, M, mlmc.L, S0, rho, num_assets, batch_size, func_X, func_payoff, recycle_beta, mode, algo, cv, av, func_batch_pricing)
        
        mlmc.X[mlmc.L] = mean_x
        mlmc.X2[mlmc.L] = mean_squared_x
        Var[mlmc.L] = mean_squared_x - mean_x**2
        m_new = np.maximum(mlmc.m[start_L:mlmc.L+1], np.ceil(2*eps**-2 * np.sqrt(Var[start_L:mlmc.L+1]*tau[start_L:mlmc.L+1])*(np.sqrt(Var[start_L:mlmc.L+1]/tau[start_L:mlmc.L+1]).sum())))
        m_new = m_new//2*2
        for l in range(start_L, mlmc.L+1):
            if m_new[l-start_L] > mlmc.m[l]:
                print(f'     updating level {l}')

                batch_size = int((batch_size_init/(M**l))//2 * 2) if batch_size_init*(M**l) > 200000000 else batch_size_init
                mlmc.X[l], mlmc.X2[l] = func_ls(T, r, q, sigma, mlmc.m[l], m_new[l-start_L], M, l, S0, rho, num_assets, batch_size, func_X, func_payoff, recycle_beta, mode, algo, cv, av, func_batch_pricing, rls_type)
                Var[l] = mlmc.X2[l] - mlmc.X[l]**2
                
        mlmc.m[start_L:mlmc.L+1] = m_new.copy()
        
        Y_L = mlmc.X[mlmc.L]
        if mlmc.L>start_L:
            Y_L_1 = mlmc.X[mlmc.L-1]
        
        print(f'Level {mlmc.L} done')
        mlmc.resident_memory.append(psutil.Process().memory_info().rss / (1024 * 1024))
        mlmc.L +=1
        
    mlmc.L-=1
    mlmc.V = sum(mlmc.X[start_L:mlmc.L+1])                 # Optionspreis
    mlmc.C = (mlmc.m[start_L:mlmc.L+1]*np.array([M**l for l in range(start_L, mlmc.L+1)])).sum()         # Kosten
    print(f'max memory:{max(mlmc.resident_memory)}, avg memory: {sum(mlmc.resident_memory)/len(mlmc.resident_memory)}')
    return {'converged with price':mlmc.V}



### Parameter:
# T                    Endzeitpunkt
# r                    Zinssatz
# q                    Dividende
# sigma                Volatilität
# M                    Basis in der Anzahl der Zeitschritte
# eps                  gesetzte Fehlerschranke
# S0                   Startwert des Underlyings
# rho                  Korrelationsmatrix
# num_assets           Anzahl der Underlyings
# batch_size           Größe der Batches, angepasst auf verfügbare Rechenleistung
# func_X               Funktion: Initiierung der Simulations-/feature-Matrix der Basisfunktionen, mögliche Wahl aus:                                       ["single_stock_X" (für ein Underlying & Monom-Basis), "legendre_X" (für ein Underlying & Legendre-Basis), "basket_X" (für bel. viele Underlyings & Monom-Basis)]
# func_payoff          Funktion: Berechnung der Auszahlungsmatrix, mögliche Wahl aus:                                                                      ["single_stock_payoff" (für ein Underlying, unabhängig von der Basis), "basket_payoff" (für bel. viele Underlyings)]
# func_ls              Funktion: vollständige Regression oder in Batches, mögliche Wahl aus:                                                               ["full_ls" (für die vollständige Regression über *alle* Pfade), "batch_ls" (für das Lösen der Regression in Batches)]
# recycle_beta         Boolean: Soll beta über versch. Level wiederverwendet werden?
# func_batch_pricing   Funktion: batch-weise Lösung des Least-Squares-Problem rekursiv oder gemittelt? (falls func_ls==batch_ls), mögliche Wahl aus:       ["mean_batch_pricing" (gemittelt), "rls_batch_pricing" (rekursiv)]
# rls_type             Funktion: Welche Variante des rekursiven Least-Squares? (falls func_batch_pricing==rls_batch_pricing), mögliche Wahl aus:           ["single_kalman", "full_inverse_kalman_wbeta", "full_inverse_kalman_wb" (siehe Thesis für eine Abgrenzung der versch. Varianten)]
# mode                 Funktion: Auf welche Weise die Regressionsgleichungen lösen? mögliche Wahl aus:                                                     ["normal" (Lösung der Normalengleichungen), "qr" (über eine QR-Zerlegung)]
# algo                 Binär: mit ("'LOO'") oder ohne ("'LSM'") Leave-One-Out-Modifikation
# cv                   Boolean: Kontrollvariate?
# av                   Boolean: Antithetische Variate (nach Giles)?
# min_L                minimale Levelanzahl
# max_L                maximale Levelanzahl
# start_L              Startlevel


# Der Code ist modular aufgesetzt, d.h. alle Kombinationen der binären und Funktions-Parameter sind möglich.
# Der Parameter "rls_type" ergibt nur Sinn, falls func_batch_pricing==rls_batch_pricing und wird ansonsten irgnoriert. Analog wird "func_batch_pricing" ignoriert, falls func_ls==full_ls.
# mode=rls ist nicht möglich, da die initiale Regression "normal" und nicht rekursiv gelöst werden muss. Daher muss auch beim rekursiven Ansatz der mode-Parameter spezifiziert werden und wird dann innerhalb der Funktion auf mdoe=rls gesetzt für spätere Iterationen über das gleiche Level.

# einer der Ansätze mit rekursiver Regression:
print(mlmc(T,r,q,sigma,M,10**-1,S0,rho,num_assets,batch_size,single_stock_X, single_stock_payoff, batch_ls, False, rls_batch_pricing, single_kalman, algo='LSM', av=True, start_L=1))
# gemittelte Regression für maximale Schnelligkeit:
print(mlmc(T,r,q,sigma,M,10**-1,S0,rho,num_assets,batch_size,single_stock_X, single_stock_payoff, batch_ls, False, mean_batch_pricing, algo='LSM', av=True, start_L=1))
# vollständige Regression:
print(mlmc(T,r,q,sigma,M,10**-1,S0,rho,num_assets,batch_size,single_stock_X, single_stock_payoff, full_ls, False, algo='LSM', av=True, start_L=1))
