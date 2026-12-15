# Pendências e preparação para a banca de qualificação

Documento de trabalho (não faz parte do PDF). Registra o que falta validar no texto, as correções feitas no conteúdo pré-existente, as perguntas prováveis da banca e as lacunas a resolver antes da qualificação.

---

## 1. Compilação

- **O projeto não foi compilado neste ambiente.** Não há distribuição TeX instalada, e o download de um motor TeX (Tectonic) foi bloqueado pela política de permissões da sessão.
- Foi feita uma **validação estática** (`scripts/validate_latex.py`), que passou em todos os itens:
  - 77 citações distintas, todas com entrada no `references.bib` (e todas as 77 entradas citadas);
  - 150 rótulos, sem duplicatas; 102 referências cruzadas distintas, todas resolvidas;
  - ambientes `\begin`/`\end` e chaves balanceados em todos os capítulos; número par de `$`;
  - todas as figuras referenciadas existem em `figuras/`;
  - nenhum caractere Unicode fora do português (por exemplo, `−`, `≈`, `✓`), que quebraria o pdfLaTeX com `inputenc`;
  - todas as siglas usadas com `\acr` estão definidas com `\newacro`.
- **Como compilar:** `pdflatex main` → `bibtex main` → `pdflatex main` → `pdflatex main` (o `datagidx` precisa de pelo menos duas passadas para a lista de abreviações). Também funciona no Overleaf (enviar a pasta inteira, compilador pdfLaTeX).
- Avisos esperados, que não impedem a compilação: *overfull hbox* em parágrafos com nomes longos em `\texttt` (por exemplo, `vsp_c-30_data_data`). As tabelas largas do Capítulo 5 estão em `adjustbox{max width=\textwidth}` e só são reduzidas se ultrapassarem a largura do texto.
- Execute `python scripts/validate_latex.py .` depois de qualquer edição. Os avisos sobre `#` em `main.tex` (definições de macros) e sobre `_` em equações exibidas são falsos positivos conhecidos.

## 2. Informações ausentes ou que precisam de validação

### Metadados e template
- [ ] **Nome do programa.** `ppcic.cls` (linhas 117 e 152) traz fixo "Programa de Pós-Graduação em Ciência da Computação", mas o pedido menciona "Mestrado em Ciência de Dados". Confirmar o nome oficial e, se for o caso, ajustar a classe (não alterada, para preservar o template).
- [ ] **Tipo de documento.** A capa e a folha de assinaturas dizem "Dissertação apresentada...". Verificar se o programa exige "Texto de qualificação" ou "Exame de qualificação".
- [ ] **Banca.** `\djury` em `main.tex` ainda tem "XXX" nos nomes dos membros.
- [ ] Ficha catalográfica, dedicatória e agradecimentos estão comentados em `0-Preambulo.tex`. Manter ou remover conforme as normas do programa.
- [ ] `ppcic.cls`, linha 204: caractere estranho ("¨") em `\dacknowledgment`. Só importa se os agradecimentos forem reativados.
- [ ] Título: o atual ("Estudo sobre Otimização de Largura de Banda em Grafos Utilizando Aprendizado por Reforço Profundo") promete mais do que os resultados mostram. Sugestão a discutir com o orientador: *"Seleção adaptativa de medidas de centralidade para a redução de largura de banda: uma avaliação experimental"*. O título em inglês está em `\dtitleen` (`main.tex`).

### Produção científica
- [ ] **Manuscrito ICITS.** O texto diz apenas "manuscrito elaborado para o ICITS". Confirmar: edição (a pasta chama-se `2026-ICITS-Peru-3`, mas o cabeçalho de `samplepaper.tex` diz "ICITS'27"), situação (submetido, aceito? há um `copyright2_assinado.pdf` na pasta) e autoria. Se aceito, atualizar a Seção "Produção científica" do Capítulo 6 com a referência completa.

### Dados e procedência
- [ ] **Hardware e software dos Estudos I a III** não estão registrados. O Capítulo 4 descreve só o ambiente dos Estudos IV e V.
- [ ] **Figuras 5 a 7 (descritores das 36 instâncias exploratórias).** O CSV que as gerou (`result_output_cuthill_autovetor_maior.csv`, segundo `main.py`) não está no repositório. As médias citadas no texto (0,05; 10,97; 29,47) vêm das linhas tracejadas das figuras. A afirmação antiga de "correlação > 0,85 entre diâmetro e distância média" foi **retirada** por não ser verificável.
- [x] **Origem da "banda inicial" da fase exploratória — resolvida.** A função `set_bandwidth` do *commit* `4b3e135` calculava `max(j−i) + max(i−j) + 1` = 2β′+1 sobre a ordem de inserção dos vértices no NetworkX. Recalculada assim, reproduz os 36 valores da tabela exploratória, e os 26 valores da coluna "Original" do artigo SBPO são idênticos a eles. Convém comentar esse achado com o orientador, porque indica que o artigo usou o mesmo cálculo.
- [ ] **Diferença entre os Estudos I e II.** A condição "centralidade sem busca local" do Estudo II repete nominalmente a configuração do Estudo I, mas tem mediana −12,1% contra −7,2% do Estudo I (mesmas 82 instâncias). Verificar se a causa é a semente ou a versão do código.
- [ ] O Estudo I usou 1 execução por instância; os números do survey (Tabela 5.5) não têm desvio padrão.

### Referências
As 24 entradas vindas do `references.bib` do manuscrito ICITS e as duas originais (`carneiro2024`, `hezah2026`) foram preservadas. As **51 entradas abaixo foram acrescentadas a partir de conhecimento geral** e precisam ter autores, páginas, volume e DOI conferidos na fonte:

`gonzaga2024book, garey1978, garey1979, chinn1982, lam1997, george1971, george1979, george1981, lim2006, lim2007, torres2015, gonzaga2018lowcost, gonzaga2018iccg, gonzaga2020achh, gonzaga2022, gonzaga2023, koohestani2011, maues2024, benzi2002, saad2003, duff2017, feo1995, mladenovic1997, newman2018, freeman1978, katz1953, bonacich1972, brin1998, boldi2014, brandes2001, fiedler1973, sutton2018, lin1992, kingma2015, thierens2005, rice1976, wolpert1997, bengio2021, dai2017, kool2019, mankowitz2023, hooker1995, henderson2018, agarwal2021, pratt1959, schuirmann1987, efron1993, demsar2006, hagberg2008, virtanen2020, paszke2019`

Prioridade de conferência:
- `maues2024` (título e páginas: ICCSA 2024, LNCS 14813), `lam1997` (Congressus Numerantium 124), `gonzaga2024book` (SBMAC, Notas em Matemática Aplicada, v. 100), `gonzaga2018lowcost`, `gonzaga2018iccg`, `gonzaga2020achh`, `gonzaga2022`, `gonzaga2023`, `koohestani2011`, `torres2015`: verificar autores e páginas.
- Entradas com prenomes abreviados por incerteza (Bernardes J. A. B., Chagas G. O., Silva L. M., coautores de Torres-Jimenez, editores Bramer/Petridis/Nolle): completar.
- `george1971` (tese, Stanford, STAN-CS-71-208), `chinn1982`, `thierens2005`, `henderson2018`, `agarwal2021`, `dai2017`, `kool2019`, `kingma2015`, `mankowitz2023`: conferir páginas e DOI.
- O Capítulo 2 cita o resultado de `maues2024` **segundo o relato do survey** (`gonzaga2025`). Se possível, ler o artigo original e confirmar.

### Revisão da literatura
- [ ] A revisão (Capítulo 2) é narrativa e crítica, e o texto declara que o **mapeamento sistemático está pendente**. A banca pode cobrar protocolo, bases, *strings* de busca e critérios de inclusão.

## 3. Correções feitas no conteúdo pré-existente

Para transparência com o orientador, as principais mudanças em relação ao texto anterior foram:

1. **Métrica da fase exploratória.** O "Decay" de 45% a 98% comparava 2β′+1 com β. A tabela foi mantida e ampliada com β₀, RCM recalculado, razão e redução sobre β₀, e o texto agora a lê criticamente (Seção 5.1).
2. **Afirmações sem sustentação removidas:** as diretrizes "densidade/diâmetro → centralidade", a de que o DQN "captura sinais topológicos", a correlação r > 0,85 e, na conclusão antiga, a de que o método supera "significativamente abordagens estáticas".
3. **Fórmula da LCR.** A pontuação `(1−α)C(v) + α·rand()` não correspondia ao código e foi substituída pela Equação (4.1), que divide os vértices em lista restrita e complemento, embaralhados separadamente.
4. **Equação ε-gulosa** corrigida (faltava o argmax).
5. **Escopo da correção de Holm** corrigido no Capítulo 4: por instância, entre as duas comparações (contra a escolha aleatória e contra o SBS), na tabela principal do Estudo IV; entre as dez instâncias nas demais análises.
6. **Preâmbulo:** `tabularx` (usado, mas não carregado) e bibliotecas TikZ adicionadas; siglas de outro trabalho (XAI, STEM) substituídas; `\dresumo` e `\dabstract` redefinidos em `main.tex`, porque a classe tinha um `\end{singlespacing}` sem par e o título em inglês de outro trabalho fixo no código; rótulos dos algoritmos em português.
7. **Bibliografia** reconstruída (77 entradas, todas citadas).
8. A conclusão antiga, comentada e vinda de outra dissertação (desigualdade de gênero), foi removida.

Arquivos novos: `figuras/fig_estudo1_vs_rcm.png`, `figuras/fig_estudo3_ganho_ruido.png` (gerados por `scripts/figs_qualif.py` a partir de `comparison/tabelas/`), três figuras copiadas de `icits2026/analise/` e os scripts em `scripts/`. **Nenhum arquivo de `comparison/` nem de `icits2026/` foi alterado.**

Para regenerar as figuras novas (a partir de `article_code/`):
```
python qualificacao/scripts/figs_qualif.py comparison/tabelas/resumo_por_instancia.csv comparison/tabelas/oracle_newdata_por_instancia.csv qualificacao/figuras
```

## 4. Perguntas prováveis da banca e onde está a resposta

| # | Pergunta provável | Resposta apoiada nos resultados | Onde |
|---|---|---|---|
| 1 | Se o DQN não funciona, qual é a contribuição? | Auditoria do Q-MCH, protocolo de avaliação, resultado negativo **com mecanismo**, identificação da regra do pai como fator dominante, evidência de que a seleção tem valor com o AP. A contribuição para Ciência de Dados é metodológica. | 1.5, 5.7, 6.2 |
| 2 | Como saber que o artigo misturou β e 2β+1? | Quatro evidências independentes: as colunas Original e Cuthill têm 52/52 valores ímpares (Q-MCH: 12/26); K₆₆ (131 = 2·65+1); Cuthill = 2β_RCM+1 exatamente em 10/26; Original = banda inicial reproduzida (2β′+1) em 26/26. | 5.2.1 |
| 3 | A comparação com o RCM é justa se o método faz milhares de construções? | Com a regra do pai, **uma decisão (15 construções)** basta para igualar ou superar o RCM em 67–100% das sementes. Mas o orçamento não conta o cálculo das centralidades (192 s em `lshp1882`), e a comparação em tempo ainda não foi feita. Reconhecer como limitação. | 5.6.1, 5.7.3 |
| 4 | SciPy e NetworkX dão RCMs diferentes. Isso não invalida o Estudo I? | Parte das vitórias nas malhas (`lshp1270`: 65 contra 38) vem do RCM do SciPy. O texto diz isso. Os Estudos IV e V usam o NetworkX. Plano: refazer o Estudo I com o NetworkX (barato). | 5.1.1, 5.7.3, 6.4 |
| 5 | Uma execução por instância basta? | Não. Por isso os Estudos III a V usam 3 e 30 sementes, e a Frente 1 repete o Estudo I com ≥ 3 sementes. A diferença de −7,2% contra −12,1% entre os Estudos I e II ilustra o problema. | 5.3, 6.4 |
| 6 | O DQN foi mal ajustado? Outros hiperparâmetros resolveriam? | O mecanismo é estrutural: a primeira transição concentra 90–97% da recompensa positiva, e o estado quase não varia depois dela (desvio de B*/B₀ ≤ 0,0025). Mudar o prêmio do empate (E2) não alterou nada. Não houve busca de hiperparâmetros: reconhecer, e apresentar as correções planejadas (incumbente, recompensa, estado). | 5.6.4, 6.4 |
| 7 | Por que o AP funciona e o UCB1 não? A comparação com o DQN é justa? | A normalização mínimo–máximo fixa o máximo no pico da 1ª decisão (≈0,9); depois, as recompensas ficam em ≈0,01 contra um bônus de ≈0,6, e o UCB1 explora uniformemente (entropia 1,000). O AP depende só da ordem das estimativas. **Confundimento reconhecido**: os bandits recebem a recompensa normalizada, e o DQN não. Ablação planejada. | 5.6.3, 6.4 |
| 8 | O GapClosed é confiável? | Não sozinho: muda de sinal com o critério do SBS (DQN: 8,1%, −36,9% ou 14,4%) e explode quando o gap SBS–VBS é pequeno (construção pai: −119% a −177%). Por isso o excesso sobre o VBS é reportado junto. | 5.5.4, 5.6.1 |
| 9 | Qual a relevância prática se o RCM é tão bom e barato? | No survey, o método vence o RCM em 21/22 matrizes (`boyd1`: −48,3%, a 3,4% do limite inferior), mas com custo de minutos a mais de uma hora. O efeito no tempo de resolução de sistemas lineares ainda não foi medido (proposta na Frente 4). | 5.2.3, 6.4 |
| 10 | Por que não comparar com metaheurísticas (VNS-band, GRASP, GPS)? | O critério de parada foi o número de construções, e não o tempo, o que impede uma comparação justa. A comparação com limite de tempo é a Frente 4. | 5.2.3, 6.4 |
| 11 | H3 e H4 não foram formuladas depois de ver os dados? | Sim, a partir da ablação do Estudo IV, e o texto declara isso. Foram testadas em experimentos novos e independentes (Estudo V). | 1.3 |
| 12 | Como η² = 62% convive com ganho mediano de 0,1%? | O efeito da centralidade é sistemático (bem acima dos 29% esperados ao acaso), mas pequeno em magnitude, porque cada valor é a melhor de 450 construções e varia pouco entre sementes. | 5.4 |
| 13 | O que é a "melhor fixa honesta"? | A centralidade escolhida com as outras sementes e avaliada na semente deixada de fora (validação *leave-one-seed-out*), para não premiar o acaso. | 4.4.3, 5.4 |
| 14 | As instâncias são representativas? | O núcleo dos Estudos IV e V é pequeno (10 discriminantes, 6 malhas `lshp`); o Estudo I cobre 104 instâncias, incluindo o survey. Generalizar exige mais instâncias com a construção pai. | 5.7.3 |
| 15 | Por que manter a fase exploratória, se a métrica estava errada? | Por transparência: ela motivou toda a investigação e ilustra o erro de métrica que também está no artigo do Q-MCH. | 5.1 |
| 16 | Qual a ligação com Ciência de Dados? | Metodologia de avaliação (referências nulas, orçamento pareado, equivalência, *bootstrap*), análise do mecanismo pelos dados de cada decisão e grafos kNN de bases de aprendizado de máquina no benchmark. | 1.5, 6.2 |
| 17 | Qual o custo das centralidades em grafos grandes? | A intermediação custa O(nm) (112 s em `lshp1882`); no survey, as centralidades dominam o tempo (`lp1`: 3.792 s). Opções: centralidades aproximadas ou baratas, ou deixar de usar centralidades, já que, com a regra do pai, elas quase não importam. | 5.2.3, 5.7.3 |
| 18 | A revisão de literatura é sistemática? | Não. É narrativa e crítica, e o mapeamento sistemático está no plano (Frente 5). | 2, 6.4 |

## 5. Lacunas a resolver antes da qualificação

Em ordem de prioridade, considerando custo e impacto:

1. [ ] **Compilar o documento** e corrigir erros e avisos (ver Seção 1).
2. [ ] **Completar os metadados:** banca, nome do programa, "dissertação" ou "qualificação", ficha.
3. [ ] **Confirmar a situação do manuscrito ICITS** e atualizar o Capítulo 6.
4. [ ] **Conferir as referências** listadas na Seção 2, começando pelas de prioridade alta.
5. [ ] **(Barato e de alto impacto) Recalcular o RCM do Estudo I com o NetworkX** nas 104 instâncias (o RCM leva menos de 1 s por instância) e atualizar as Tabelas 5.1 a 5.5. Isso responde diretamente à pergunta 4.
6. [ ] (Barato) Rodar a ablação PP em `bcsstk05` e investigar a diferença entre os Estudos I e II.
7. [ ] Validar o cronograma (Tabela 6.1) com o orientador e com os prazos do programa.
8. [ ] Preparar os slides com as figuras-chave: `fig_icits_construcao_vs_rcm.png` (regra do pai), `fig_icits_gapclosed_ic.png` (AP), `fig_icits_escolha_vbs.png` (DQN ≈ acaso), `fig_estudo1_vs_rcm.png`, `fig_estudo3_ganho_ruido.png` e um slide com as quatro evidências da mistura de métricas.
9. [ ] Ensaiar as respostas da Seção 4, em especial as perguntas 1, 3, 6 e 7.
