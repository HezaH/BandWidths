"""Validação estática do projeto LaTeX da qualificação (sem compilar).

Uso: python validate_latex.py <pasta_qualificacao>
"""
import re
import sys
from collections import Counter
from pathlib import Path

root = Path(sys.argv[1])
main = (root / "main.tex").read_text(encoding="utf-8")
files = [root / "main.tex"] + sorted((root / "capitulos").glob("*.tex"))
texts = {f: f.read_text(encoding="utf-8") for f in files}

problems = []


def strip_comments(s):
    out = []
    for line in s.splitlines():
        m = re.search(r"(?<!\\)%", line)
        out.append(line[:m.start()] if m else line)
    return "\n".join(out)


clean = {f: strip_comments(t) for f, t in texts.items()}
included = [f for f in files if f.name == "main.tex" or
            re.search(r"\\include\{capitulos/" + re.escape(f.stem) + r"\}", strip_comments(main))]
print("arquivos incluídos:", [f.name for f in included])
alltxt = "\n".join(clean[f] for f in included)

# 1. citações
bib = (root / "references.bib").read_text(encoding="utf-8")
bibkeys = re.findall(r"@\w+\s*\{\s*([^,\s]+)\s*,", bib)
dup = [k for k, c in Counter(bibkeys).items() if c > 1]
if dup:
    problems.append(f"chaves duplicadas no .bib: {dup}")
cites = set()
for m in re.finditer(r"\\cite(?:t|p|alt|alp|author|year)?\*?(?:\[[^\]]*\])*\{([^}]*)\}", alltxt):
    cites.update(k.strip() for k in m.group(1).split(",") if k.strip())
missing = sorted(cites - set(bibkeys))
if missing:
    problems.append(f"citações sem entrada no .bib: {missing}")
print(f"citações distintas: {len(cites)}; entradas no .bib: {len(bibkeys)}; não citadas: {len(set(bibkeys) - cites)}")

# 2-3. rótulos e referências
labels = re.findall(r"\\label\{([^}]*)\}", alltxt)
dl = [k for k, c in Counter(labels).items() if c > 1]
if dl:
    problems.append(f"rótulos duplicados: {dl}")
refs = set(re.findall(r"\\(?:ref|eqref|autoref|pageref)\{([^}]*)\}", alltxt))
mr = sorted(refs - set(labels))
if mr:
    problems.append(f"referências a rótulos inexistentes: {mr}")
print(f"rótulos: {len(labels)}; referências distintas: {len(refs)}")

# 4-5. ambientes e chaves
for f in included:
    s = clean[f]
    stack = []
    for m in re.finditer(r"\\(begin|end)\{([^}]*)\}", s):
        kind, env = m.groups()
        line = s.count("\n", 0, m.start()) + 1
        if kind == "begin":
            stack.append((env, line))
        else:
            if not stack:
                problems.append(f"{f.name}:{line} \\end{{{env}}} sem \\begin")
            elif stack[-1][0] != env:
                problems.append(f"{f.name}:{line} \\end{{{env}}} fecha \\begin{{{stack[-1][0]}}} (linha {stack[-1][1]})")
                stack.pop()
            else:
                stack.pop()
    if stack and f.name != "main.tex":
        problems.append(f"{f.name}: ambientes não fechados {stack}")
    t = re.sub(r"\\[{}]", "", s)
    depth = 0
    for i, ch in enumerate(t):
        depth += (ch == "{") - (ch == "}")
        if depth < 0:
            problems.append(f"{f.name}:{t.count(chr(10), 0, i) + 1} chave fechando sem abrir")
            depth = 0
    if depth != 0:
        problems.append(f"{f.name}: saldo de chaves {depth}")
    # $ balanceado (ignora \$)
    d = len(re.findall(r"(?<!\\)\$", s))
    if d % 2:
        problems.append(f"{f.name}: número ímpar de $ ({d})")

# 6. figuras
for f in included:
    for m in re.finditer(r"\\includegraphics(?:\[[^\]]*\])?\{([^}]*)\}", clean[f]):
        p = root / m.group(1)
        if not p.exists():
            problems.append(f"{f.name}: figura inexistente {m.group(1)}")

# 7. caracteres especiais fora de matemática e ambientes tabulares
tab_envs = ("tabular", "tabularx", "longtable", "align", "array", "algorithmic", "tikzpicture")
for f in included:
    s = clean[f]
    for ln, line in enumerate(s.splitlines(), 1):
        nomath = re.sub(r"(?<!\\)\$.*?(?<!\\)\$", "", line)
        if re.search(r"(?<![\\\w{])_", re.sub(r"\\texttt\{[^}]*\}|\\label\{[^}]*\}|\\ref\{[^}]*\}|\\eqref\{[^}]*\}|\\cite\w*\{[^}]*\}|\\includegraphics(\[[^\]]*\])?\{[^}]*\}|\\url\{[^}]*\}", "", nomath)):
            problems.append(f"{f.name}:{ln} '_' fora de matemática: {line.strip()[:90]}")
        if re.search(r"(?<!\\)#", nomath) and "newcommand" not in line and "renewcommand" not in line:
            problems.append(f"{f.name}:{ln} '#' sem escape: {line.strip()[:90]}")
        if re.search(r"\d\s*%", texts[f].splitlines()[ln - 1]) and not re.search(r"\d\s*\\%", texts[f].splitlines()[ln - 1]):
            pass
    # & fora de ambientes tabulares
    depth = []
    for ln, line in enumerate(s.splitlines(), 1):
        for m in re.finditer(r"\\(begin|end)\{([^}]*)\}", line):
            if m.group(2) in tab_envs or m.group(2) in ("equation", "eqnarray", "cases", "matrix", "pmatrix", "bmatrix"):
                if m.group(1) == "begin":
                    depth.append(m.group(2))
                elif depth:
                    depth.pop()
        if not depth and re.search(r"(?<!\\)&", re.sub(r"\\begin\{(cases|array|pmatrix|bmatrix)\}.*?\\end\{\1\}", "", line)) \
                and "\\\\" not in line and "\\begin{cases}" not in line:
            problems.append(f"{f.name}:{ln} '&' fora de tabela: {line.strip()[:90]}")

# porcentagem sem escape em texto (ex.: '40,5%' que viraria comentário)
for f in included:
    for ln, line in enumerate(texts[f].splitlines(), 1):
        for m in re.finditer(r"(\d)%", line):
            if line[max(0, m.start()) : m.start() + 1] and not line[: m.start() + 1].rstrip().endswith("\\"):
                problems.append(f"{f.name}:{ln} '%' sem escape após número: {line.strip()[:90]}")

# 8. Unicode fora do conjunto do português (problemático com inputenc utf8 em pdfLaTeX)
ok = set("áéíóúâêôãõçàüÁÉÍÓÚÂÊÔÃÕÇÀÜ–—“”‘’ºª")
for f in included:
    for ln, line in enumerate(texts[f].splitlines(), 1):
        bad = {ch for ch in line if ord(ch) > 127 and ch not in ok}
        if bad:
            problems.append(f"{f.name}:{ln} caracteres Unicode possivelmente não suportados {sorted(bad)}: {line.strip()[:70]}")
        if "ª" in line or "º" in line:
            problems.append(f"{f.name}:{ln} ordinal ª/º (preferir \\textordfeminine ou texto): {line.strip()[:70]}")

# 9. siglas
acros = set(re.findall(r"\\newacro\{([^}]*)\}", strip_comments(main)))
used = set(re.findall(r"\\acr\{([^}]*)\}", alltxt))
if used - acros:
    problems.append(f"\\acr sem \\newacro: {sorted(used - acros)}")
print(f"siglas definidas: {len(acros)}; usadas com \\acr: {len(used)}; definidas e não usadas: {sorted(acros - used)}")

# 10. .bib: chaves balanceadas por entrada e campos mínimos
for m in re.finditer(r"@(\w+)\s*\{\s*([^,\s]+)\s*,", bib):
    start = m.end()
    depth, i = 1, start
    while i < len(bib) and depth:
        depth += (bib[i] == "{") - (bib[i] == "}")
        i += 1
    body = bib[start:i - 1]
    if depth:
        problems.append(f".bib: entrada {m.group(2)} sem fechamento")
    for fld in ("author", "title", "year"):
        if m.group(1).lower() not in ("misc", "online") and not re.search(fld + r"\s*=", body, re.I):
            if not (fld == "author" and re.search(r"editor\s*=", body, re.I)):
                problems.append(f".bib: {m.group(2)} sem campo {fld}")

print("\n".join(problems) if problems else "nenhum problema encontrado")
print(f"total de problemas: {len(problems)}")
