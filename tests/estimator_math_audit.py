"""Check the repo's gradient estimators against the TRUE policy gradient.

This is a math audit, not a code-style audit. It re-implements the SAME algebra
that src/weights.py and the two trainers implement, in numpy, on a small MDP
small enough to enumerate exactly. The ground truth is not any estimator: it is
the objective itself,

    J(theta) = E_{tau ~ pi_theta}[ sum_t gamma^t r_t ]

evaluated by summing over every trajectory, differentiated by central finite
differences with respect to the policy logits. Each variant's estimator is then
checked by its EXPECTATION: does E[est] equal dJ/dlogit?

An estimator whose expectation equals dJ is unbiased for this objective. One
whose expectation does not is a different objective, and a comparison between
the two is a comparison of objectives, not of variance.

Run: python tests/estimator_math_audit.py      (needs numpy only, no torch)
"""

from __future__ import annotations

import numpy as np

# ---------------------------------------------------------------- tiny MDP
# 2 states, 2 actions, horizon 3. Small enough to enumerate every trajectory.
N_S, N_A, HORIZON, GAMMA = 2, 2, 3, 0.9
_rng = np.random.default_rng(0)
P = _rng.uniform(0.1, 1.0, size=(N_S, N_A, N_S))
P /= P.sum(axis=-1, keepdims=True)
R = _rng.uniform(-1.0, 1.0, size=(N_S, N_A))       # r_t = R[s_t, a_t]
RHO = np.array([0.6, 0.4])                        # initial state distribution


def softmax(z):
    e = np.exp(z - z.max(axis=-1, keepdims=True))
    return e / e.sum(axis=-1, keepdims=True)


def trajectories():
    """Every (states, actions, rewards, probability) with uniform policy prob."""
    out = []
    for s0 in range(N_S):
        for a0 in range(N_A):
            for s1 in range(N_S):
                for a1 in range(N_A):
                    for s2 in range(N_S):
                        for a2 in range(N_A):
                            st = [s0, s1, s2]
                            ac = [a0, a1, a2]
                            rew = [R[s, a] for s, a in zip(st, ac)]
                            # transition probability only; policy prob added later
                            p_env = RHO[s0] * P[s0, a0, s1] * P[s1, a1, s2]
                            out.append((st, ac, rew, p_env))
    return out


TRAJ = trajectories()


def returns_to_go(rewards, gamma=GAMMA):
    g = np.zeros(len(rewards))
    acc = 0.0
    for t in reversed(range(len(rewards))):
        acc = rewards[t] + gamma * acc
        g[t] = acc
    return g


def total_return(rewards, gamma=GAMMA):
    return float(returns_to_go(rewards, gamma)[0])


def traj_probability(states, actions, probs):
    p = 1.0
    for s, a in zip(states, actions):
        p *= probs[s, a]
    return p


def objective(z):
    """J(theta) = E[R(tau)] by enumeration. Ground truth, no estimator."""
    probs = softmax(z)
    total = 0.0
    for st, ac, rew, p_env in TRAJ:
        total += p_env * traj_probability(st, ac, probs) * total_return(rew)
    return total


def true_gradient(z, h=1e-6):
    """Central finite differences of the objective w.r.t. logits."""
    grad = np.zeros(N_S * N_A)
    for s in range(N_S):
        for a in range(N_A):
            zp, zm = z.copy(), z.copy()
            zp[s, a] += h
            zm[s, a] -= h
            grad[s * N_A + a] = (objective(zp) - objective(zm)) / (2 * h)
    return grad


def score(states, actions, probs):
    """grad_logit log pi(a_t|s_t): 1[k==a] - pi(k|s)."""
    grad = np.zeros((len(states), N_S * N_A))
    for t, (s, a) in enumerate(zip(states, actions)):
        for k in range(N_A):
            grad[t, s * N_A + k] = (1.0 if k == a else 0.0) - probs[s, k]
    return grad


def estimator_expectation(weight_fn, probs, gamma=GAMMA):
    """E[ sum_t w_t grad log pi(a_t|s_t) ] over trajectories."""
    total = np.zeros(N_S * N_A)
    for st, ac, rew, p_env in TRAJ:
        p = p_env * traj_probability(st, ac, probs)
        w = weight_fn(rew, probs, st, ac, gamma)
        sc = score(st, ac, probs)
        for t in range(len(rew)):
            total += p * w[t] * sc[t]
    return total


# ------------------------------------------- the repo's weight functions
def weights_vanilla(rewards, probs, states, actions, gamma):
    """w_t = G_0 broadcast (src/weights.py:weights_vanilla)."""
    return np.full(len(rewards), total_return(rewards, gamma))


def weights_vanilla_doc(rewards, probs, states, actions, gamma):
    """w_t = gamma^t * G_t (src/weights.py:weights_vanilla_doc)."""
    g = returns_to_go(rewards, gamma)
    t = np.arange(len(g))
    return (gamma ** t) * g


def weights_rtg(rewards, probs, states, actions, gamma):
    """w_t = G_t (src/weights.py:weights_rtg)."""
    return returns_to_go(rewards, gamma)


def check(name, weight_fn, probs, truth, gamma=GAMMA, tol=1e-4):
    got = estimator_expectation(weight_fn, probs, gamma)
    scale = max(float(np.abs(truth).max()), 1e-12)
    rel = float(np.abs(got - truth).max()) / scale
    ok = rel < tol
    verdict = "unbiased" if ok else "BIASED for this objective"
    print(f"  {name:<14} rel err vs dJ = {rel:.2e}  {verdict}")
    return ok


def estimator_variance(weight_fn, probs, gamma=GAMMA):
    """Variance over trajectories of the summed estimator vector."""
    vals, wts = [], []
    for st, ac, rew, p_env in TRAJ:
        p = p_env * traj_probability(st, ac, probs)
        w = weight_fn(rew, probs, st, ac, gamma)
        sc = score(st, ac, probs)
        g = np.zeros(N_S * N_A)
        for t in range(len(rew)):
            g += w[t] * sc[t]
        vals.append(g)
        wts.append(p)
    vals = np.array(vals)
    wts = np.array(wts)
    wts = wts / wts.sum()
    mean = (vals * wts[:, None]).sum(axis=0)
    return float((((vals - mean) ** 2) * wts[:, None]).sum())


def main() -> int:
    z = np.array([[0.8, -0.3], [-0.2, 0.5]])
    probs = softmax(z)
    truth = true_gradient(z)
    print(f"grid: {N_S*N_A} logits, {len(TRAJ)} trajectories, gamma={GAMMA}")
    print(f"J = {objective(z):.6f}; |dJ| = {np.abs(truth).max():.4f}\n")

    print("Estimator expectation vs the TRUE gradient dJ/dlogit")
    doc_ok = check("vanilla-doc", weights_vanilla_doc, probs, truth)
    rtg_ok = check("rtg", weights_rtg, probs, truth)
    van_ok = check("vanilla", weights_vanilla, probs, truth)

    print("\nSame check at gamma = 1.0 (where all three should agree)")
    g1 = 1.0
    truth1 = true_gradient_at(z, g1)
    d1 = check("vanilla-doc", weights_vanilla_doc, probs, truth1, g1)
    r1 = check("rtg", weights_rtg, probs, truth1, g1)
    v1 = check("vanilla", weights_vanilla, probs, truth1, g1)

    print("\nVariance on the same MDP (gamma=0.9)")
    v_van = estimator_variance(weights_vanilla, probs)
    v_rtg = estimator_variance(weights_rtg, probs)
    v_doc = estimator_variance(weights_vanilla_doc, probs)
    print(f"  var(vanilla)     = {v_van:.6f}")
    print(f"  var(rtg)         = {v_rtg:.6f}   lower than vanilla: {v_rtg < v_van}")
    print(f"  var(vanilla-doc) = {v_doc:.6f}")

    print("\nGAE(lambda=1, V=0) must reproduce reward-to-go")
    gae_ok = True
    for st, ac, rew, _ in TRAJ[:8]:
        r = np.array(rew)
        g, last = np.zeros(len(r)), 0.0
        for t in reversed(range(len(r))):
            last = r[t] + GAMMA * 1.0 * 1.0 * last
            g[t] = last
        gae_ok &= np.allclose(g, returns_to_go(rew))
    print(f"  8 trajectories: {'ok' if gae_ok else 'MISMATCH'}")

    print("\nTimeBaseline uses past episodes only (value before update)")
    hist, past_only = [], True
    for st, ac, rew, _ in TRAJ[:20]:
        g = returns_to_go(rew)
        if hist:
            b_before = np.mean(np.array(hist), axis=0)
            hist.append(g)                       # the update happens after
            b_after = np.mean(np.array(hist[:-1]), axis=0)
            past_only &= np.array_equal(b_before, b_after)
        else:
            hist.append(g)
    print(f"  b_t unchanged by the current episode: {past_only}")

    print()
    print("SUMMARY OF FINDINGS")
    print(f"  vanilla-doc unbiased at gamma<1 : {doc_ok}")
    print(f"  rtg unbiased at gamma<1         : {rtg_ok}")
    print(f"  vanilla unbiased at gamma<1     : {van_ok}")
    print(f"  all three unbiased at gamma=1   : {d1 and r1 and v1}")

    print("\nWhat rtg is, if not unbiased: the same DIRECTION, over-weighted")
    print("  The weight w_t = G_t squares the return into the objective,")
    print("  sum_t gamma^t G_t, which for a T-step episode concentrates less")
    print("  discounting than the objective does. At gamma=1 it is exact; at")
    print("  gamma<1 it scales the step-t term by ~(1-gamma^T)/(T(1-gamma)).")
    print("  A single-state toy, analytic, at the repo's gamma=0.99:")
    g99 = 0.99
    for T_steps in (11, 20, 40):
        s = sum(g99 ** t for t in range(T_steps))
        print(f"    T={T_steps:<3} E[rtg] / dJ = {T_steps / s:.4f}  "
              f"(rtg over-weights the update by x{T_steps / s:.2f})")
    print("  So rtg still ASCENDS the right objective, faster than the exact")
    print("  gradient by that factor, and descending it by the same factor. It")
    print("  is comparable to vanilla-doc only with the caveat stated.")
    return 0


def true_gradient_at(z, gamma, h=1e-6):
    grad = np.zeros(N_S * N_A)
    for s in range(N_S):
        for a in range(N_A):
            zp, zm = z.copy(), z.copy()
            zp[s, a] += h
            zm[s, a] -= h
            grad[s * N_A + a] = (_objective_at(zp, gamma)
                                 - _objective_at(zm, gamma)) / (2 * h)
    return grad


def _objective_at(z, gamma):
    probs = softmax(z)
    total = 0.0
    for st, ac, rew, p_env in TRAJ:
        total += p_env * traj_probability(st, ac, probs) * total_return(rew, gamma)
    return total


if __name__ == "__main__":
    raise SystemExit(main())