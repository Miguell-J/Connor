# ============================================================
# 8) CURVAS DE LOSS (compara todas as execuções que existem no Drive)
# ============================================================
import matplotlib.pyplot as plt

_runs = {}
for _h in sorted(RUNS_DIR.glob("*/history.json")):
    try:
        _runs[_h.parent.name] = json.loads(_h.read_text())
    except Exception:
        pass

if not _runs:
    print("Ainda não há histórico salvo.")
else:
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.5))
    for name, h in _runs.items():
        if h["val"]:
            v = np.array(h["val"], dtype=float)
            axes[0].plot(v[:, 1] / 1e9, v[:, 2], marker=".", label=name)
            axes[1].plot(v[:, 3], v[:, 2], marker=".", label=name)
            print(f"{name:>20}: val loss {v[-1, 2]:.4f} | {v[-1, 1] / 1e9:.2f} B tokens | {v[-1, 3]:.1f} h de treino")
    axes[0].set_xlabel("tokens vistos (bilhões)")
    axes[1].set_xlabel("horas de treino")
    for ax in axes:
        ax.set_ylabel("val loss")
        ax.grid(alpha=0.3)
        ax.legend()
    axes[0].set_title("Eficiência por dado")
    axes[1].set_title("Eficiência por tempo de GPU")
    plt.tight_layout()
    plt.show()
