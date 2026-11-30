"""modelos avançados — smoke test de instalacao dos modelos avancados (STab, TabPFNv2,
KAN, TabKAN, Mitra). NAO treina nada — so verifica, via metadata do PyPI
(sem baixar os wheels pesados), se cada pacote existe, se e de fato o
modelo esperado, e quais dependencias pesadas ele carrega.

Resultado documentado honestamente em
reports/tables/modelos_avancados_smoke_test.md (ver esse arquivo
para a analise completa) — este script e so a parte reprodutivel/auditavel
da checagem.
"""
from __future__ import annotations
import json
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

PACOTES = {
    "stab": "candidato a STab (Transformer tabular)",
    "tabpfn": "TabPFN v2",
    "pykan": "KAN (Kolmogorov-Arnold Network)",
    "tabkan": "TabKAN",
    "mitra": "candidato a Mitra (Amazon)",
    "autogluon.tabular": "Mitra via extra [mitra] do AutoGluon",
}


def consulta_pypi(pacote: str) -> dict | None:
    url = f"https://pypi.org/pypi/{pacote}/json"
    try:
        with urllib.request.urlopen(url, timeout=15) as resp:
            return json.load(resp)
    except Exception as e:
        return {"erro": str(e)}


def main():
    linhas = []
    for pacote, descricao in PACOTES.items():
        info = consulta_pypi(pacote)
        if info is None or "erro" in info:
            linhas.append({"pacote": pacote, "papel_esperado": descricao, "existe_no_pypi": False,
                            "versao": None, "resumo": info.get("erro") if info else "erro desconhecido",
                            "depende_de_torch": None})
            continue

        resumo = info["info"].get("summary", "")
        versao = info["info"].get("version", "")
        deps = info["info"].get("requires_dist") or []
        depende_torch = any("torch" in d.lower() for d in deps)

        linhas.append({
            "pacote": pacote, "papel_esperado": descricao, "existe_no_pypi": True,
            "versao": versao, "resumo": resumo, "depende_de_torch": depende_torch,
        })
        print(f"{pacote:<20} v{versao:<10} | torch={depende_torch} | {resumo}")

    import pandas as pd
    tabela = pd.DataFrame(linhas)
    out_tables = ROOT / "reports" / "tables"
    out_tables.mkdir(parents=True, exist_ok=True)
    tabela.to_csv(out_tables / "modelos_avancados_smoke_test_pacotes.csv", index=False)
    print(f"\nSalvo: {out_tables / 'modelos_avancados_smoke_test_pacotes.csv'}")

    print("\nConclusao: ver reports/tables/modelos_avancados_smoke_test.md "
          "para a analise completa (STab e Mitra sao colisoes de nome no PyPI; "
          "TabPFN/KAN/TabKAN dependem de torch; PyTorch nao instala neste "
          "ambiente dentro de um tempo razoavel — recomendacao: Kaggle Notebook).")


if __name__ == "__main__":
    main()
