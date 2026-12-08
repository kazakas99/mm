# Edvin Katenel
# III laboratorinis darbas, variantas 9
# x''(t) + K^2 x(t) = F(t),  x(0) = X0,  x'(0) = V0
import os
import sys
import numpy as np
import sympy as sp
import matplotlib.pyplot as plt
from scipy.integrate import solve_ivp

sys.stdout.reconfigure(encoding='utf-8')
os.chdir(os.path.dirname(os.path.abspath(__file__)))

#parametrai
K = 2              # savasis dažnis: lygtyje x'' + K^2 x, t. y. x'' + 4x
A, W1 = 1, 3       # pirmasis dešinės pusės narys A*sin(W1*t) = 1*sin(3t)
B, W2 = 9, 1       # antrasis dešinės pusės narys B*cos(W2*t) = 9*cos(t)
F = "A*sin(W1*t) + B*cos(W2*t)"   # dešinė pusė F(t); galima rašyti bet kokią, pvz. "5*sin(2*t) - cos(t)", "exp(-t)", "t**2"
X0, V0 = 0, 2      # pradinės sąlygos: x(0) = X0, x'(0) = V0
T_MAX = 20         # kintamojo intervalas: 0 <= t <= T_MAX (sprendimui ir grafikams)
RODYTI = True      # True - atidaro grafikų langus, False - tik išsaugo .png failus
#

K, A, W1, B, W2, X0, V0 = (sp.nsimplify(v) for v in (K, A, W1, B, W2, X0, V0))
t = sp.symbols('t', real=True)
x = sp.Function('x')
FT = sp.nsimplify(sp.sympify(F, locals={'A': A, 'W1': W1, 'B': B, 'W2': W2, 't': t}))
print(f"Lygtis: x'' + {K**2}x = {FT},  x(0) = {X0},  x'(0) = {V0}")

# analizinis sprendinys su SymPy
lygtis = sp.Eq(x(t).diff(t, 2) + K**2 * x(t), FT)
spr = sp.dsolve(lygtis, x(t), ics={x(0): X0, x(t).diff(t).subs(t, 0): V0})
x_sympy = sp.simplify(spr.rhs)
print("SymPy sprendinys:  x(t) =", x_sympy)


def harmonikos(f):
    """F(t) išskaido į narius c*sin(w t), c*cos(w t) (konstanta - c*cos(0 t)); kitaip None."""
    nariai = []
    for narys in sp.Add.make_args(sp.expand(f)):
        c, g = narys.as_independent(t, as_Add=False)
        if g == 1:
            nariai.append((c, sp.Integer(0), sp.cos))
        elif isinstance(g, (sp.sin, sp.cos)) and (g.args[0] / t).is_number:
            nariai.append((c, sp.simplify(g.args[0] / t), type(g)))
        else:
            return None
    return nariai


# rankinis sprendinys (neapibrėžtųjų koeficientų metodas, kai nėra rezonanso)
harm = harmonikos(FT)
rezonansas = harm is not None and any(w == K for c, w, f in harm)
x_ranka = None
if harm is None:
    print("F(t) nėra sin, cos ir konstantų suma: rankinis sprendinys ir periodas neskaičiuojami.")
elif rezonansas:
    print("Rezonansas: išorinės jėgos dažnis lygus savajam dažniui K =", K)
else:
    dalys = [(c / (K**2 - w**2), w, f) for c, w, f in harm]
    C1 = X0 - sum(p for p, w, f in dalys if f == sp.cos)
    C2 = (V0 - sum(p * w for p, w, f in dalys if f == sp.sin)) / K
    x_ranka = C1 * sp.cos(K * t) + C2 * sp.sin(K * t) + sum(p * f(w * t) for p, w, f in dalys)
    print("Rankinis sprendinys: x(t) =", x_ranka)
    print("Skirtumas su SymPy:", sp.simplify(x_ranka - x_sympy))
    R = sp.sqrt(C1**2 + C2**2)
    print(f"Laisvųjų svyravimų amplitudė R = sqrt(C1^2 + C2^2) = {R} = {float(R):.6f}")

# patikrinimas: įstatome į lygtį ir pradines sąlygas
print("Įstačius į lygtį:", sp.simplify(x_sympy.diff(t, 2) + K**2 * x_sympy - FT))
print("x(0) =", sp.simplify(x_sympy.subs(t, 0)), "  x'(0) =", sp.simplify(x_sympy.diff(t).subs(t, 0)))

# skaitinis sprendinys (solve_ivp, RK45) palyginimui
fx = sp.lambdify(t, x_sympy, 'numpy')
fv = sp.lambdify(t, x_sympy.diff(t), 'numpy')
fF = sp.lambdify(t, FT, 'numpy')
fk = float(K)
sist = lambda tt, y: [y[1], float(fF(tt)) - fk**2 * y[0]]
sk = solve_ivp(sist, (0, T_MAX), [float(X0), float(V0)], method='RK45',
               rtol=1e-10, atol=1e-12, dense_output=True)
tt = np.linspace(0, T_MAX, 4000)
x_an = fx(tt) * np.ones_like(tt)
x_sk = sk.sol(tt)[0]
print(f"max |analizinis - skaitinis| intervale [0; {T_MAX}] = {np.max(np.abs(x_an - x_sk)):.3e}")

# periodas ir amplitudė
periodinis = False
if x_ranka is not None:
    dazniai = ([K] if R != 0 else []) + [w for c, w, f in harm if c != 0 and w != 0]
    dazniai = list(dict.fromkeys(dazniai))
    periodinis = len(dazniai) > 0 and all((d / dazniai[0]).is_rational for d in dazniai)
if periodinis:
    g = dazniai[0]
    for d in dazniai[1:]:
        g = sp.gcd(g, d)
    T = 2 * sp.pi / g
    tp = np.linspace(0, float(T), 200001)
    xp = fx(tp) * np.ones_like(tp)
    AMP = np.max(np.abs(xp))
    print(f"Dažniai: {dazniai};  periodas T = 2*pi/({g}) = {T} = {float(T):.6f}")
    print(f"Amplitudė max|x(t)| = {AMP:.6f} (kai t = {tp[np.argmax(np.abs(xp))]:.6f} + nT)")
    XMAX, XMIN = xp.max(), xp.min()
    print(f"Svyravimų ribos: {XMIN:.6f} <= x(t) <= {XMAX:.6f};  (max - min)/2 = {(XMAX - XMIN) / 2:.6f}")
    print("Kai t -> +oo: sprendinys aprėžtas ir periodinis (neslopsta ir neauga).")
elif rezonansas:
    print("Kai t -> +oo: svyravimų amplitudė neaprėžtai auga (rezonansas), periodo nėra.")
elif x_ranka is not None:
    print("Kai t -> +oo: sprendinys aprėžtas, bet neperiodinis (dažnių santykis iracionalus arba x pastovus).")
else:
    print(f"max|x(t)| intervale [0; {T_MAX}] = {np.max(np.abs(x_an)):.6f};  "
          "elgesį, kai t -> +oo, matyti iš sprendinio formulės ir grafiko.")

# grafikai
plt.rcParams.update({"font.size": 11})
pav = rf"$x''+{sp.latex(K**2)}x={sp.latex(FT)}$, $x(0)={sp.latex(X0)}$, $x'(0)={sp.latex(V0)}$"

fig, ax = plt.subplots(figsize=(11, 4.4))
ax.plot(tt, x_an, 'C0', lw=1.8, label='$x(t)$')
if periodinis:
    ax.axhline(XMAX, color='C3', ls='--', lw=1, label=rf'$\max x={XMAX:.4f}$')
    ax.axhline(XMIN, color='C2', ls='--', lw=1, label=rf'$\min x={XMIN:.4f}$')
    for n in range(1, int(T_MAX / float(T)) + 1):
        ax.axvline(n * float(T), color='0.5', ls=':', lw=1)
    ax.plot([], [], color='0.5', ls=':', label=rf'$t=nT$, $T={sp.latex(T)}$')
ax.set_xlabel('$t$'); ax.set_ylabel('$x(t)$'); ax.set_title(pav, fontsize=11)
ax.grid(alpha=.3); ax.legend(fontsize=9, loc='upper center', bbox_to_anchor=(0.5, -0.17), ncol=4)
fig.tight_layout(); fig.savefig('fig1_sprendinys.png', dpi=200)

if x_ranka is not None:
    fig, ax = plt.subplots(figsize=(11, 4.4))
    ax.plot(tt, float(C1) * np.cos(fk * tt) + float(C2) * np.sin(fk * tt), 'C1', lw=1.2,
            label=rf'laisvieji: ${sp.latex(C1 * sp.cos(K * t) + C2 * sp.sin(K * t))}$')
    spalvos = ['C2', 'C4', 'C5', 'C6', 'C8', 'C9']
    for i, (p, w, f) in enumerate(dalys):
        if p != 0:
            narys = p * f(w * t)
            ax.plot(tt, sp.lambdify(t, narys, 'numpy')(tt) * np.ones_like(tt), spalvos[i % len(spalvos)],
                    lw=1.2, label=rf'priverstiniai: ${sp.latex(narys)}$')
    ax.plot(tt, x_an, 'k', lw=2, alpha=.6, label='$x(t)$ (suma)')
    ax.set_xlabel('$t$'); ax.set_ylabel('$x$'); ax.set_title('Sprendinio dedamosios', fontsize=11)
    ax.grid(alpha=.3); ax.legend(fontsize=9, loc='upper center', bbox_to_anchor=(0.5, -0.17), ncol=4)
    fig.tight_layout(); fig.savefig('fig2_dedamosios.png', dpi=200)

fig, ax = plt.subplots(figsize=(5.5, 5))
ax.plot(x_an, fv(tt) * np.ones_like(tt), 'C0', lw=1.2)
ax.plot(float(X0), float(V0), 'ro', ms=7, label=rf'$(x(0);\,x^{{\prime}}(0))=({sp.latex(X0)};\,{sp.latex(V0)})$')
ax.set_xlabel('$x$'); ax.set_ylabel("$x'$"); ax.set_title('Fazinė trajektorija', fontsize=11)
ax.grid(alpha=.3); ax.legend(fontsize=9)
fig.tight_layout(); fig.savefig('fig3_fazine.png', dpi=200)

fig, (a1, a2) = plt.subplots(1, 2, figsize=(11, 4))
a1.plot(tt, x_an, 'C0', lw=2.5, alpha=.5, label='analizinis (SymPy)')
a1.plot(tt[::80], x_sk[::80], 'k.', ms=5, label='skaitinis (solve_ivp)')
a1.set_xlabel('$t$'); a1.set_ylabel('$x(t)$'); a1.grid(alpha=.3); a1.legend(fontsize=9)
a2.semilogy(tt[1:], np.abs(x_an - x_sk)[1:] + 1e-17, 'C3', lw=1)
a2.set_xlabel('$t$'); a2.set_ylabel('|analizinis - skaitinis|'); a2.grid(alpha=.3, which='both')
fig.tight_layout(); fig.savefig('fig4_palyginimas.png', dpi=200)

if RODYTI:
    plt.show()
