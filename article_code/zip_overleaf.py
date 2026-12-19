"""Compacta uma pasta de projeto LaTeX em .zip para enviar ao Overleaf.

O conteúdo da pasta vai para a raiz do .zip (o main.tex fica na raiz, como o
Overleaf espera). Arquivos gerados na compilação e arquivos de trabalho que não
fazem parte do projeto ficam de fora.

Uso:
    python zip_overleaf.py <pasta> [-o saida.zip] [--excluir PADRAO ...]
                                   [--incluir-tudo] [--listar]

Exemplos:
    python zip_overleaf.py qualificacao_v2
    python zip_overleaf.py qualificacao_v2 -o C:/Users/eu/Desktop/qualif.zip
    python zip_overleaf.py qualificacao_v2 --excluir "figuras/rascunho_*" --listar

Só usa a biblioteca padrão do Python.
"""
import argparse
import fnmatch
import sys
import zipfile
from pathlib import Path

# Pastas ignoradas em qualquer nível.
PASTAS_IGNORADAS = {
    ".git", "__pycache__", ".vscode", ".idea",
    "erros_log", "_template_original", "_minted", "auto",
}

# Arquivos gerados pelo LaTeX/BibTeX/datagidx e outros que o Overleaf recria.
PADROES_IGNORADOS = [
    "*.aux", "*.log", "*.out", "*.toc", "*.lof", "*.lot", "*.brf",
    "*.bbl", "*.blg", "*.fls", "*.fdb_latexmk", "*.synctex.gz", "*.synctex",
    "*.nav", "*.snm", "*.vrb", "*.run.xml", "*-blx.bib", "*.idx", "*.ind",
    "*.ilg", "*.glo", "*.gls", "*.glg", "*.acn", "*.acr", "*.alg", "*.ist",
    "*.xdy", "*.dvi", "*.ps", "*.zip",
    "*.md", "*.pyc", "Thumbs.db", ".DS_Store", "desktop.ini", "*~", "*.bak",
]

LIMITE_ARQUIVOS = 2000        # limite de arquivos por upload no Overleaf
LIMITE_MB = 50                # limite de tamanho por upload no Overleaf


def pdfs_de_saida(pasta: Path) -> set:
    """PDFs com o mesmo nome de um .tex da raiz (ex.: main.pdf) são saída da
    compilação. PDFs usados como figura ou anexo (ex.: ficha.pdf) são mantidos."""
    return {p.with_suffix(".pdf").name for p in pasta.glob("*.tex")}


def deve_incluir(rel: Path, padroes: list, pdfs_saida: set) -> bool:
    if any(parte in PASTAS_IGNORADAS for parte in rel.parts[:-1]):
        return False
    nome, rel_str = rel.name, rel.as_posix()
    if len(rel.parts) == 1 and nome in pdfs_saida:
        return False
    return not any(fnmatch.fnmatch(nome, p) or fnmatch.fnmatch(rel_str, p) for p in padroes)


def coletar(pasta: Path, padroes: list, incluir_tudo: bool) -> list:
    pdfs_saida = set() if incluir_tudo else pdfs_de_saida(pasta)
    arquivos = []
    for caminho in sorted(pasta.rglob("*")):
        if not caminho.is_file():
            continue
        rel = caminho.relative_to(pasta)
        if incluir_tudo or deve_incluir(rel, padroes, pdfs_saida):
            arquivos.append((caminho, rel))
    return arquivos


def main() -> int:
    ap = argparse.ArgumentParser(description="Compacta uma pasta LaTeX para upload no Overleaf.")
    ap.add_argument("pasta", help="pasta do projeto (a que contém o main.tex)")
    ap.add_argument("-o", "--saida", help="arquivo .zip de saída (padrão: <pasta>.zip ao lado da pasta)")
    ap.add_argument("--excluir", nargs="*", default=[], metavar="PADRAO",
                    help="padrões extras a excluir, por nome ou caminho relativo (ex.: '*.csv' 'figuras/old_*')")
    ap.add_argument("--incluir-tudo", action="store_true",
                    help="não exclui nada (exceto o próprio .zip de saída)")
    ap.add_argument("--listar", action="store_true",
                    help="só mostra o que entraria no .zip, sem criá-lo")
    args = ap.parse_args()

    pasta = Path(args.pasta).resolve()
    if not pasta.is_dir():
        print(f"Erro: '{pasta}' não é uma pasta.", file=sys.stderr)
        return 1

    saida = Path(args.saida).resolve() if args.saida else pasta.with_suffix(".zip")
    if saida.suffix.lower() != ".zip":
        saida = saida.with_suffix(".zip")

    padroes = PADROES_IGNORADOS + list(args.excluir)
    arquivos = [(c, r) for c, r in coletar(pasta, padroes, args.incluir_tudo) if c.resolve() != saida]

    if not arquivos:
        print("Nenhum arquivo para compactar.", file=sys.stderr)
        return 1

    if not any(r.as_posix() == "main.tex" for _, r in arquivos):
        tex_raiz = [r.name for _, r in arquivos if len(r.parts) == 1 and r.suffix == ".tex"]
        print(f"Aviso: não há main.tex na raiz. .tex na raiz: {tex_raiz or 'nenhum'}. "
              "No Overleaf, defina o documento principal em Menu > Main document.")

    total_bytes = sum(c.stat().st_size for c, _ in arquivos)

    if args.listar:
        for c, r in arquivos:
            print(f"{c.stat().st_size / 1024:10.1f} KB  {r.as_posix()}")
        print(f"\n{len(arquivos)} arquivos, {total_bytes / 2**20:.2f} MB (sem compressão). Nada foi criado.")
        return 0

    saida.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(saida, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=9) as zf:
        for caminho, rel in arquivos:
            zf.write(caminho, arcname=rel.as_posix())  # barras '/' para o Overleaf

    tamanho_mb = saida.stat().st_size / 2**20
    print(f"Criado: {saida}")
    print(f"{len(arquivos)} arquivos; {total_bytes / 2**20:.2f} MB originais -> {tamanho_mb:.2f} MB compactados.")
    if len(arquivos) > LIMITE_ARQUIVOS or tamanho_mb > LIMITE_MB:
        print(f"Aviso: o Overleaf aceita até {LIMITE_ARQUIVOS} arquivos e {LIMITE_MB} MB por upload.")
    print("No Overleaf: New Project > Upload Project > selecione o .zip.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
