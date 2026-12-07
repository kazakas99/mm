# III laboratorinis darbas, variantas 9

Materialaus taško priverstiniai svyravimai:

x'' + 4x = sin(3t) + 9 cos t, x(0) = 0, x'(0) = 2.

Analizinis sprendinys rastas ranka (neapibrėžtųjų koeficientų metodas) ir su SymPy (`dsolve`),
palygintas su skaitiniu sprendiniu (`scipy.integrate.solve_ivp`). Ištirtas elgesys, kai t → +∞,
rastas periodas T = 2π ir amplitudė.

## Failai

| Failas | Kas tai |
|---|---|
| `lab3_var9.py` | programa (parametrai keičiami failo viršuje) |
| `ataskaita.tex` / `ataskaita.pdf` | ataskaita |
| `fig*.png` | grafikai |
| `output.txt` | programos išvestis |

## Paleidimas

```
pip install numpy scipy sympy matplotlib
python lab3_var9.py
```
