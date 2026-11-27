# Model dynamics, pricing and identification

## Two variance horizons

Under the risk-neutral measure, each variance factor $V_i$, for $i\in\{s,f\}$, follows a Cox–Ingersoll–Ross (CIR) process,

$$dV_i=\kappa_i(\theta_i-V_i)dt+\xi_i\sqrt{V_i}\,dB_i.$$

The innovation in the continuous return is $\sqrt{V_s}dW_s+\sqrt{V_f}dW_f+\sqrt{b(t)}dW_e$. Each pair $(W_i,B_i)$ has correlation $\rho_i$. The two pairs and $W_e$ are mutually independent. Ordering $\kappa_s<\kappa_f$ fixes the factor labels. Their half-lives are $\log(2)/\kappa_i$ years. Expected future diffusive variance is

$$\sum_{i=s,f}\left[\theta_i+(V_{i,t}-\theta_i)e^{-\kappa_i u}\right]+b(t+u).$$

Opposite signs for the two initial deviations from their long-run means allow an interior extremum. An announcement at time $e$ contributes $b_e(t)=(1-\alpha)s_e^2\,\mathbf1_{[e-\Delta,e)}(t)/\Delta$, with $\Delta$ measured in years. It also produces an independent normally distributed log-price jump with variance $\alpha s_e^2$ and mean $-\alpha s_e^2/2$. Summing $b_e$ over announcements gives $b$. The announcements share a common amplitude $s_e$. Integration uses the exact time remaining in each window and the indicator $t<e\le T$. The supplied settings use a two-calendar-day window and $\alpha=0.75$. For an expiry spanning the entire window, the two Gaussian components have the same effect on vanillas at a given total variance. The split is fixed.

Outside announcement windows, the correlation between the continuous return and the innovation in total variance is

$$\frac{\rho_s\xi_s V_s+\rho_f\xi_f V_f}{\sqrt{(V_s+V_f)(\xi_s^2 V_s+\xi_f^2 V_f)}}.$$

At a given total variance, changing the factor mix can change the skew. [Christoffersen, Heston and Jacobs, 2009](https://doi.org/10.1287/mnsc.1090.1065)

## Jumps and short-dated skew

The first jump process is an independent tempered Lévy process with negative jumps and Lévy density $C e^{-G|x|}|x|^{-1-Y}\mathbf1_{x<0}$. For $C>0$ and $1<Y<2$, it has infinite activity, infinite variation and finite variance. Its annual cumulant is compensated so that the normalized price is a martingale,

$$\psi(z)=C\Gamma(-Y)\left[(G+z)^Y-G^Y-z\{(G+1)^Y-G^Y\}\right].$$

In the presence of a strictly positive instantaneous Brownian component, asymmetric stable-like small jumps can produce a divergent at-the-money (ATM) skew of order $T^{(1-Y)/2}$ away from announcement dates. This mechanism is already present in the constant-diffusion submodel. Skew is measured with respect to forward log-moneyness. Setting $C=0$ removes this source of singularity. The numerical test uses illustrative parameters. Daily observations cannot resolve a limit on a scale of seconds. [Figueroa-López and Ólafsson, 2016](https://doi.org/10.1007/s00780-016-0313-3)

The second jump process is a Cox process with intensity $\ell V_f$ and marks $J=-E$, where $E\sim\mathrm{Exp}(\eta)$. Its frequency varies with the factor mix. The marks and the underlying Poisson mechanism are independent of the Brownian motions. The compensated contribution to the cumulant per unit of intensity is

$$h(z)=\frac{\eta}{\eta+z}-1+\frac{z}{\eta+1}=\frac{z(z-1)}{(\eta+1)(\eta+z)}.$$

The jump cumulants vanish at $z=0,1$. Fixing $G=18$ and $\eta=20$ limits the number of free parameters. A Cox mark thus produces a mean log-price drop of 5%. Intensity is measured in events per year.

## Transform and pricing engine

For a time to expiry of $T$ years, write $X=\log(S_{t+T}/F_{t,t+T})$. Under deterministic carry, $M(z)=\mathbb E_t[e^{zX}]$. Set $a=(z^2-z)/2$, $a_s=a$ and $a_f=a+\ell h(z)$. The Riccati equations are

$$D_i'=a_i+(\rho_i\xi_i z-\kappa_i)D_i+\tfrac12\xi_i^2D_i^2,\qquad A_i'=\kappa_i\theta_iD_i,\qquad D_i(0)=A_i(0)=0.$$

The log moment is $\sum_i(A_i+D_i V_{i,t})+T\psi(z)+a\,s_e^2 H$, where $H$ is the announcement exposure and already incorporates the weighting by $\alpha$. The closed form is evaluated on the line $z=1/2+iu$. The engine subtracts the Black transform at 25% volatility and adds back the exact Black price. Gauss–Legendre quadrature uses nine frequency bands with $u$ proportional to $1/\sqrt T$. Validation subdivides the bands and extends the tail. A discrepancy above 0.05 normalized spread units stops the affected variant from being reported. Checks include price bounds, vertical spreads and convexity at the observed strikes.

The CuPy engine evaluates the FP64 formulas from the original CUDA kernel. The CPU engine evaluates them in double precision with NumPy. For a given candidate, one transform serves all strikes at the same expiry. Phases, weights and buffers remain in memory during calibration. One CUDA kernel evaluates the transforms. The other distributes the integrals across contracts and candidates, with a reduction within each warp. The Jacobian uses batched finite differences. The trust-region reflective (TRF) solver runs on the host. The benchmark times an initialized batch from end to end, including parameter and price transfers.

## Market prices and calibration objective

A hash of the series–strike pair holds out about one fifth of strikes before forward estimation. Calls and puts at the same strike stay together. At each expiry, the forward is the weighted median of $K+(C_{mid}-P_{mid})/D$ over at least three training pairs. Each weight is the inverse square of the sum of the spreads, with a floor of two points on that sum. If there are too few pairs, the engine uses the same-day settlement of a TX or mini-MTX future from the same series. The audit records the source and exclusions. The reference continuously compounded rate is 2% with ACT/365. Using a futures price as the forward assumes a negligible convexity adjustment.

One out-of-the-money (OTM) option is retained at each strike. Eligibility requires positive volume, a valid two-sided quote, a bid below the no-arbitrage ceiling, $|\log(K/F)|\le 0.25$, and a spread no greater than 60% of the midpoint. The last quotes across contracts may be asynchronous. Actual TXO settlement uses the average over the final thirty minutes. The engine approximates this average with a terminal level tied to the series forward. The approximation can matter near expiry.

The `market` objective gives each expiry equal weight. For each option, $s_i$ is the maximum of the half-spread, the tick size and $10^{-4}F$. With $e_i=(P_i-mid_i)/s_i$, the loss per option is $2(\sqrt{1+e_i^2}-1)$. The `points` objective minimizes the mean of $(P_i-mid_i)^2$, weighting contracts equally. Reported normalized RMSE always uses $s_i$. Implied volatility errors are in volatility points and are reported with the number of market midpoints and model prices that permit inversion.

The program screens starting points from a fixed-seed Latin hypercube and runs six bounded TRF optimizations. One starting point comes from the simpler model. Mean-reversion speeds, variance scales and volatility of volatility use log coordinates. The baseline Heston bounds cover the full aggregate variance range of the two-factor model.

| Parameter | Heston | Slow factor | Fast factor |
|---|---:|---:|---:|
| Initial and long-run variance | 0.0001–2.4 | 0.0002–0.6 | 0.0002–0.6 |
| Mean-reversion speed per year | 0.03–300 | 0.12–7.9 | 8–120 |
| Volatility of volatility | 0.02–10 | 0.035–6 | 0.035–6 |
| Correlation | −0.995–0.995 | −0.985–0.985 | −0.985–0.985 |

The full model also fits $C\in[0,0.095]$, $Y\in[1.1,1.85]$ and $\ell\in[0,300]$. It fits $s_e\in[0,0.065]$ when the training data span an announcement or its window. The CIR dynamics remain nonnegative. Calibration allows parameter values for which zero is attainable.

## Regularization and information in prices

**EtenduReg** uses the same price and variance dynamics as the unrestricted extended model. Its `market` calibration adds two penalties to the robust spread-scaled loss described above. The first penalizes structural parameters. The second shrinks full-model prices toward those of a two-factor diffusion fitted to training quotes. For example, the second term stabilizes prices around the forward when a given expiry has few quoted strikes.

Let $L_0$ be the unrestricted full model’s market loss on the current training set, with a numerical floor of $10^{-12}$. Let $u$ denote the parameters scaled to the unit cube and $u^0$ the reference values in `hr/native.py`. The regularized objective is

$$
L_{\mathrm{market}}(u)
+\frac{\lambda L_0}{d}\sum_{j\in\mathcal S}\left(\frac{u_j-u_j^0}{0.25}\right)^2
+\frac{\gamma L_0}{m}\sum_{a\in\mathcal A}\left(\frac{P_u(a)-P_{\mathrm{pilot}}(a)}{s_0}\right)^2 .
$$

$\mathcal S$ contains the $d$ free structural components. The two current variances enter the prices but are excluded from the first penalty. The pilot fits ten diffusion parameters by least squares in index points. The weight for each quote is proportional to $1/(s_i+\operatorname{median}(s_i))$. The scale $s_0$ is the larger of the pilot’s training RMSE in points and the median $s_i$ on that training set.

Each training expiry supplies five reference contracts. Their forward log-strikes are $xq(T)$, with $x\in\{-1.25,-0.625,0,0.625,1.25\}$, $q(T)=\min(0.20,\sqrt{I(T)})$, and $I(T)$ the expected integrated variance of the pilot’s two factors. Forwards and discount factors come from the training data in the fold. The pricing engine computes reference prices at the forward and in both wings. The total number of reference contracts is $m$.

A hash of the series–strike pair assigns the outer training set to three inner folds. For each fold, the program rebuilds the forwards, refits the pilot diffusion and unrestricted model, then fits ten pairs of weights using two starting points. The grid is $\lambda\in\{0.1,1\}$ and $\gamma\in\{0,0.1,1,10,100\}$. Selection minimizes $\sqrt{\sum_j\mathrm{SSE}_j/\sum_j n_j}$ in points over quotes from all three validation folds. The final fit recalculates the pilot and estimates the parameters on the entire outer training set. The `regularization` entry in `results.json` contains the validation tables, pilot parameters and pilot prices on the grid. If a fold has too few quotes, the program explicitly falls back to the unrestricted model.

Both `--objective points` and the historical `--objective market --market-regularization legacy` use only the structural penalty. They compare $\lambda\in\{0,0.01,0.1,1,10\}$ and select the highest weight whose mean loss across the three folds is within one empirical standard error of the minimum. The two procedures select weights under different criteria.

Singular value decomposition (SVD) uses the price Jacobian in normalized coordinates, with each row divided by $s_i\sqrt n$. The rank threshold is $10^{-4}$ times the largest singular value. The `Etendu` profiles fix one coordinate at a time and re-optimize the others. Grid points within 5% of the lowest loss explored provide examples of relatively compatible fits. The `sample_price_min/max` columns describe the fits actually computed. The SVD and the grid give local diagnostics. Global bounds and coverage probabilities would require additional assumptions. For `EtenduReg`, the SVD measures the information in quotes alone. [Cui, del Baño Rollin and Germano, 2017](https://arxiv.org/abs/1511.08718)

In the chronological transfer test, structural parameters are frozen at the preceding session’s estimates. Only initial variances are fitted on the new session’s training strikes, using forwards available on that date. The held-out strikes then measure transfer accuracy. The experiment uses these contemporaneous inputs.

## Calibration by expiry

The new variants use the full regularized `EtenduReg` model as their affine core. Two families are fitted per session. A single family and a single pair of penalty weights are selected for all expiries. TXO option settlements can serve as auxiliary observations. They come from the same official report as the bid–ask quotes.

**Factor clocks.** Let $A_j(T)=\int_0^T c_j(t)\,dt$ for each factor $j=s,f$. The clock rates $c_j$ are positive, constant between successive training maturities and bounded between 0.15 and 4. Beyond the last calibrated expiry the rates revert to 1. Each CIR factor and its contribution to returns are evaluated at time $A_j$. The Cox process follows the fast factor’s clock. Tempered small jumps and dated events follow calendar time. At a fixed maturity, the distribution is obtained by multiplying $(v_j,\theta_j,\kappa_j,\xi_j)$ by $A_j(T)/T$. This identity follows by a change of variable in the Riccati equation. Every maturity uses the same FP64 engine, forward convention and discount factor. `EtenduHorloges` has common dynamics across strikes and expiries.

**Mixture of marginal distributions.** The second family prices at $0.35P_{\mathrm{affine}}+0.65P_{\mathrm{grid}}$. The 35% weight was fixed before the first evaluation. The grid variables are the time values of normalized calls at strikes $K/F\in\{0,\exp(0.012j),2\}$ for $j=-26,\ldots,26$. In the discrete component the call is worth 1 at strike zero and 0 at strike 2. The constraints enforce nonnegative time value, strike convexity and normalized calls that are nondecreasing in maturity. Interpolation is linear in strike and maturity. Before the first expiry it starts from intrinsic value. After the last expiry the auxiliary distribution is held fixed. Differences in slope give the probabilities of a nonnegative discrete distribution with mean 1, within solver tolerance. Calendar ordering applies to the normalized underlying under deterministic carry. These marginals price vanilla options. A path-dependent product would require an additional joint specification for this component.

**Loss and selection.** The algorithm retains essential put–call parity pairs when inner validation could otherwise remove an expiry with no fallback future. Within the outer training set it distributes the other strikes in a series over three folds. Forwards are rebuilt within each fold. The core, pilot and Heston model are refitted after removing quotes and settlements for the hidden strikes from the raw inputs. Both calls and puts at outer test strikes are excluded. For a series with at least two distinct training strikes, eligible settlements must fall between the smallest and largest training strikes. With only one training strike, a series retains the contributions of its quote and the core. Deterministic sampling caps settlements at 41 per series.

Within each family, errors against the midpoint are measured in points, downweighted for wider spreads and normalized within each expiry. Groups with fewer than six quotes receive a confidence factor of $\min(1,n/6)$. Penalty levels are 0.03, 0.3 and 3. Settlement weights are 0, 0.25, 1, 4 and 16. The clock penalty centers log rates at zero with a scale of 0.35. The discrete surface penalizes deviations from the core prices and their curvature. OSQP solves the sparse quadratic program on CPU. Affine reference prices, clock evaluations and price sensitivities use NumPy or CuPy according to the selected backend.

For each series with at least three inner-validation observations, the program computes the ratio of the candidate’s pooled RMSE to baseline Heston’s pooled RMSE. It minimizes the largest ratio and breaks ties using their mean. The outer test also includes series with too few inner-validation observations. `EtenduEcheances` denotes the inner-validation winner, `EtenduHorloges` the best affine factor-clock variant, `EtenduCotations` the selection with zero settlement weight, and `HestonReglements` the one-factor Heston model fitted to both sources with the selected weight. The per-date outputs record the structural parameters of `EtenduReg`, the expiry grid and the checks. Better vanilla pricing can coexist with weak identification of factors or jumps.

## Overnight session

With `--session night`, the program reads only TXO overnight quotes assigned to the report date and sets the valuation time to 05:00 in Taipei. Each fold estimates its forwards exclusively by parity from its own training quotes. Regular-session settlements, including futures settlements, are published later and are excluded. An expiry with fewer than three eligible parity pairs is dropped. [TXO trading hours](https://www.taifex.com.tw/enl/eng2/tXO) · [TAIFEX trading-date convention](https://www.taifex.com.tw/enl/eng3/optDailyMarketView)
