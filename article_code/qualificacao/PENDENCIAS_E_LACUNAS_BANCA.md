# Pendências e lacunas para a banca de qualificação

Documento de trabalho. Não faz parte do PDF e não vai para o zip do Overleaf (o `zip_overleaf.py` exclui `*.md`). Recriado em `qualificacao/` em 19/12/2026, porque a versão original estava em `qualificacao_v2/`, que foi apagada. Registra o estado da compilação, o que foi verificado contra os dados, o que ainda precisa ser confirmado e as lacunas que podem enfraquecer a argumentação perante a banca.

---

## 1. Compilação

- **O documento não foi compilado neste ambiente.** Não há distribuição TeX instalada, e o download de um motor TeX portátil (Tectonic) foi bloqueado pela política de permissões da sessão.
- Foi feita uma **validação estática**, sem erros reais:
  - 77 citações, todas com entrada no `references.bib`;
  - 155 rótulos sem duplicatas, e todas as 104 referências cruzadas resolvidas;
  - ambientes e chaves balanceados em todos os capítulos;
  - nenhum caractere Unicode fora do Latin-1, que quebraria o pdfLaTeX com `inputenc`;
  - todas as figuras referenciadas existem em `figuras/`.
- **Correções de compilação feitas em relação ao template** (todas em `main.tex`, sem alterar `ppcic.cls`):
  1. `\djury`: o quarto membro abria um `minipage` sem fechá-lo, o que quebrava todas as tabelas e figuras ("Not in outer par mode"). O bloco foi comentado, com instrução para reativar.
  2. `subfigure`: conflita com o `tocloft` da classe ("\c@lofdepth already defined") e não é usado. Foi desativado, junto com `\thesubfigure`.
  3. `\dresumo` e `\dabstract`: na classe, terminam com `\end{singlespacing}` sem o `\begin`. Foram redefinidos em `main.tex` com o mesmo leiaute. O `\dabstract` também trazia fixo o título em inglês de outro trabalho e era chamado com 1 argumento em vez de 2.
  4. `pbox`, `svg`, `pgf-pie` e o `tikz` duplicado: não usados, desativados para reduzir o tempo de compilação.
  5. Siglas `XAI` e `STEM` (de outro trabalho) substituídas pelas siglas do texto; `\graphicspath` apontava para `./figures/`, que não existe; `\headheight` ajustado para 13,6 pt (elimina um aviso por página).
- **Como compilar:** `pdflatex main` → `bibtex main` → `pdflatex main` → `pdflatex main`. O `datagidx` (lista de abreviações) precisa de pelo menos duas passadas.
- **Diagnóstico do log de 17/12/2026 (`erros_log/raw_logs.txt`):** não há erro de LaTeX. O log termina cortado no meio de uma palavra, na página 2 do Capítulo 1, e os auxiliares mostram que uma passada anterior já tinha chegado à página 52: o Overleaf interrompeu por limite de tempo. Para reduzir o custo de cada passada, sem compilar localmente:
  - o TikZ, o pacote mais pesado do preâmbulo, foi desativado, e as duas figuras que o usavam (grade 5×5 e laço do agente) foram refeitas com `tabular`;
  - `ulem`, `longtable` e `csquotes`, não usados, foram desativados;
  - as cinco figuras `fig_*.png` foram convertidas de RGBA para RGB, para que o pdfTeX as copie sem recodificar a cada passada (os originais RGBA estão em `qualificacao_backup_2026-12-14/figuras/`);
  - o roteiro de compilação por partes está comentado em `main.tex`.
  Esses ganhos não foram medidos. Se o tempo ainda estourar, siga o roteiro do `main.tex` ou compile localmente.
- **Overleaf gratuito:** o log do projeto antigo (`erros_log/raw_logs.txt`, ainda nesta pasta) termina truncado no Capítulo 2 sem nenhuma linha de erro (`!`), o que indica interrupção por limite de tempo, e não erro de sintaxe. Se acontecer o mesmo aqui, use as linhas `\includeonly` comentadas em `main.tex` (compilar por partes) ou compile localmente.
- Avisos esperados, que não impedem a compilação: *overfull hbox* em nomes longos em `\texttt` (por exemplo, `vsp_msc10848_300sep_100in_1Kout`) e destinos duplicados `page.` do hyperref nas páginas pré-textuais.
- **Organização das pastas (19/12/2026):** `qualificacao/` passou a ser a pasta única e final, com `main.tex`, `references.bib`, capítulos e figuras vindos do template corrigido (antigo `qualificacao_v2`). Os arquivos que estavam antes em `qualificacao/` (incluindo o `main.tex` modificado e o `PENDENCIAS_E_PREPARACAO_BANCA.md`) estão em `qualificacao_backup_2026-12-14/`. Os artefatos `main.pdf`, `main.lof`, `main.lot` e `main.brf` desta pasta são de outro trabalho e não são gerados por este texto.

## 1a. Revisão da redação (19/12/2026)

- Todos os capítulos foram revisados no **estilo de escrita** do TCC em `reference_tcc/`: conectivos (Primeiramente, Em seguida, Dessa forma, Com isso, Além disso, Em suma, Por fim), "Segundo \citet{...}", "O presente trabalho", voz passiva moderada. A estrutura do template, o nível de qualificação de mestrado e os erros de português do TCC (por exemplo, "em detrimento" no sentido de "em função de") **não** foram copiados.
- Foram reescritos: o Resumo e o Abstract; a Introdução inteira; todos os parágrafos de prosa do Capítulo 2; as aberturas e os parágrafos explicativos dos Capítulos 3 e 4; a introdução, as lições, as sínteses e a discussão do Capítulo 5; a abertura, a síntese, as contribuições, as limitações e as considerações finais do Capítulo 6.
- Parágrafos densos em números, tabelas, equações, legendas e as "Frentes" do plano de trabalho foram mantidos. Um script conferiu que cada parágrafo reescrito manteve os mesmos `\cite`, `\ref`, `\label`, `\acr`, trechos em `$...$` e números. Há duas trocas intencionais de `\citep` por `\citet`, ambas em "Segundo \citet{gonzaga2025}".
- Sobre plágio: o texto é redação própria a partir dos dados e do código do projeto, e as ideias de terceiros estão citadas. A semelhança com o TCC é só de estilo. Os trechos que retomam o manuscrito do ICITS'27 (tabela de posicionamento e figura da grade) estão marcados como "Adaptada do manuscrito". Se o programa exigir, declare o uso de ferramentas de IA na redação; o manuscrito do ICITS já traz essa declaração.

## 2. Verificação dos números contra os dados

Todos os números dos Capítulos 4 e 5 foram conferidos contra `comparison/tabelas/`, `comparison/*.html`, `icits2026/results/`, `icits2026/analise/` e o código (`agent_dqn.py`, `environment_icits.py`, `bandits.py`, `main_survey.py`, `enviroment.py`, `modules/components/constructive.py`). Quase tudo conferiu. Correções feitas em relação ao texto do projeto antigo:

| Ponto | Antes | Agora | Fonte |
|---|---|---|---|
| Tempo do RCM no survey | "menos de 1 s mesmo no maior grafo" | no máximo 5,8 s (`lp1`); < 0,3 s exceto `lp1` e `boyd1` | `resumo_por_instancia.csv` (`rcm_time_s`) |
| Coluna *m* da tabela exploratória | contagens do registro original (19 linhas divergentes; famílias `orsirr`, `bfwa`, `dw` em dobro) | arestas do grafo processado; a legenda explica a diferença | `resumo_por_instancia.csv` |
| Decay de `lshp1561` e `bcsstk01` | 97,8 e 59,1 | 97,7 e 59,2 (arredondamento do valor exato) | recalculado |
| Maior distância VBS–aleatória | "`shl_0`, 2,2%" | `shl_0` em unidades (10,7); em termos relativos, `bcsstk01` (2,6%) | `consideracoes_icits.html` |
| Ablação PP | "em nenhuma combinação o DQN difere ($p_H=1$)" | só vale para DQN-PP contra aleatória-PP | `table5_ablation.csv`, `table4_posthoc.csv` |
| Custo de aprendizado (−0,3% / +14,2%) | atribuído a "máquinas compartilhadas" | etapas executadas em momentos e cargas diferentes; afirmação não verificável | `RELATORIO_ANALITICO.md` §6.6 |
| Empates com a construção pai | "47% a 72% nas malhas" | nas quatro malhas maiores (12% e 22% em `lshp265` e `lshp406`) | relatório E2 |
| Convergência | "80% a 83% do ganho total" | cerca de 80% (79,6% a 83%) do ganho após a primeira decisão | `convergencia_artigo.csv` |
| Última melhoria | 108 e 38 | 108,5 e 38,5 | idem |
| Escala do UCB1 (0,9 / 0,01 / 0,6) | apresentados como medidos | apresentados como ordens de grandeza estimadas (só existem no texto de `analise_consideracoes.py`); o bônus foi recalculado ($\sqrt{2\ln 300/43}\approx0{,}51$) | `analise_consideracoes.py` |

**Sem fonte bruta independente:** as colunas "Inicial", "Centralidade", "β obtido" e "Decay" da fase exploratória existem só como bloco fixo em `qualificacao/scripts/gen_tabelas.py` (o registro original). As Figuras 5 a 7 (densidade, distância média e diâmetro das 36 instâncias) vêm de um CSV que não está no repositório (`result_output_cuthill_autovetor_maior.csv`, segundo `main.py`).

## 3. Metadados e template (decidir com o orientador)

- [ ] **Banca:** `\djury` em `main.tex` ainda tem "XXX".
- [ ] **Tipo de documento:** a capa e a folha de assinaturas (fixas em `ppcic.cls`) dizem "Dissertação apresentada...". Verificar se o PPCIC exige "Texto de qualificação" ou "Exame de qualificação". Para mudar sem editar a classe, basta redefinir `\dcover` e `\dsignatures` em `main.tex`.
- [ ] **Título:** o título atual promete otimização "utilizando aprendizado por reforço profundo", mas o resultado central é que o DQN, nesta formulação, não supera a escolha aleatória. Sugestão a discutir: *"Seleção adaptativa de medidas de centralidade para a redução de largura de banda: uma avaliação experimental"*. O título em inglês está em `\dtitleen`.
- [ ] Ficha catalográfica, dedicatória e agradecimentos estão comentados em `0-Preambulo.tex` (opcionais na qualificação). Antes de reativar os agradecimentos, corrigir o caractere de trema espúrio em `\dacknowledgment` (`ppcic.cls`, linha 204).

## 4. Manuscrito ICITS

- O texto descreve o artigo como **"manuscrito preparado para o ICITS'27"**, em versão anonimizada para revisão, porque é o que `2026-ICITS-Peru-3/samplepaper.tex` mostra (cabeçalho "ICITS'27 English submissions ... anonymized review version"; autores "Anonymous Authors").
- **Não há evidência de aceite.** O arquivo `copyright2_assinado.pdf` dessa pasta é uma licença Springer de **outro artigo** ("Integrating Heterogeneous Legacy Soil Data for Smart Agriculture", CISTI 2026), e a subpasta `figuras/` contém figuras desse outro trabalho. Não usar esse PDF como evidência de aceite.
- [ ] Confirmar a situação (submetido, aceito, edição 2026 ou 2027) e atualizar a Seção "Produção científica" do Capítulo 6.

## 6. Lacunas que podem comprometer a argumentação perante a banca

Em ordem de risco. A coluna "Mitigação" indica o que fazer antes da qualificação ou como responder.

| # | Lacuna | Por que é arriscada | Mitigação |
|---|---|---|---|
| 1 | **Estudo I com uma semente e RCM do SciPy.** "77 de 104" e "21 de 22 no survey" vêm de uma execução por instância, e o RCM do SciPy é fraco em algumas malhas (`lshp1270`: 65 contra 38 no NetworkX). | É o resultado mais citável e o mais frágil. | Barato: recalcular o RCM com o NetworkX nas 104 instâncias (< 6 s por instância) e repetir com ≥ 3 sementes. Enquanto isso, o texto já o classifica como "comprovado, com uma semente". |
| 2 | **Núcleo pequeno nos Estudos IV e V:** 10 instâncias discriminantes, 6 delas malhas `lshp`. | Generalização das conclusões sobre o DQN e o AP. | Reconhecido nas ameaças à validade; ampliar com a construção pai (Frente 3/4). |
| 3 | **Confundimento na comparação AP × DQN:** só os *bandits* recebem a recompensa normalizada. | A conclusão "um *bandit* supera o DQN" pode ser atribuída à normalização. | Ablação da Frente 2 (DQN com normalização; AP sem). O texto classifica a explicação como hipótese. |
| 4 | **Sem busca de hiperparâmetros do DQN.** | Pergunta provável: "o DQN não foi mal ajustado?". | Responder com o mecanismo: a 1ª transição concentra 90–97% do sinal, e o estado quase não varia; mudar o prêmio do empate (E2) não alterou nada. Reconhecer a ausência de busca. |
| 5 | **Orçamento em construções, não em tempo; sem comparação com metaheurísticas.** As centralidades dominam o custo (`lp1`: 3.792 s; intermediação 112 s em `lshp1882`). | Impede afirmar competitividade prática. | Frente 4 (limite de tempo, VNS-band, GPS). |
| 6 | **Estudos I e II divergem na mesma configuração:** mediana −7,2% contra −12,1%. | Sugere variabilidade não controlada ou mudança de código. | Verificar sementes e versão do código; o texto reconhece a diferença. |
| 7 | **Defeitos de implementação já identificados:** α = 0 e α = 1 são equivalentes (Estudo II); o conjunto de vértices PP é sorteado por execução. | Invalida conclusões sobre esses dois valores de α e infla a variância com início PP. | Declarados nas ameaças à validade; correção na Frente 1. |
| 8 | **Fase exploratória sem dados brutos completos** (ver Seção 2). | A banca pode pedir os dados das Figuras 5 a 7. | O texto já retira as conclusões derivadas dessas figuras; recuperar o CSV ou regenerá-las. |
| 9 | **Revisão narrativa, não sistemática.** | Cobrança comum em qualificação. | Declarado no Capítulo 2; mapeamento sistemático na Frente 5. |
| 10 | **Ambiente dos Estudos I a III não registrado.** | Reprodutibilidade dos tempos. | Declarado no Capítulo 4; padronizar na repetição. |
| 11 | **Afirmação sobre a MCH citada via survey.** O texto afirma, "segundo o relato do survey", que a ordem aleatória superou as centralidades na construção do VNS-band. | Citação de segunda mão. | Ler o artigo original (`maues2024`) e confirmar (ver a Seção 7). |
| 12 | **Mistura de métricas no artigo do Q-MCH, do próprio grupo de pesquisa.** | Assunto delicado; requer cuidado na apresentação. | Alinhar a forma de apresentar com o orientador; as quatro evidências estão na Seção 5.2.1. |

## 7. Conferência das referências na fonte

O `references.bib` (77 entradas, todas citadas) é o do projeto antigo. No antigo, 51 entradas tinham sido escritas de memória. Todas foram conferidas em Crossref, zbMATH, OpenAlex, Semantic Scholar, nas páginas das editoras e na lista de referências do survey (`pdf_files/A survey of heuristics for matrix bandwidth reduction.pdf`):

- **Nenhuma entrada inexistente.** As 51, além de `gonzaga2025` e `carneiro2024`, existem com os autores, veículo, volume e páginas indicados.
- **Corrigidas:** `gonzaga2018iccg`, `gonzaga2022` e `virtanen2020` (faltava o número do fascículo).
- **Não confirmados online:** o número do relatório da tese de George (STAN-CS-71-208) e a cidade da editora de `gonzaga2024book`.
- **`maues2024`:** o survey (p. 6, §4.2.1) diz que a ordem aleatória da lista de adjacência foi a melhor na construção do VNS-band, como o texto relata. O resumo do artigo destaca outra comparação (múltiplas centralidades contra só o grau), e o Capítulo 2 agora registra as duas. O texto completo não foi lido (acesso fechado); convém lê-lo antes da banca.
- O estilo `dcu` não imprime DOIs; por isso eles não foram acrescentados.
- Atenção: a referência [4] do survey dá Papadimitriou (1976) como "Comput. J. 16, 177–192", o que está errado. A entrada correta, já no `.bib`, é Computing 16(3):263–270.

## 8. Perguntas prováveis da banca e onde está a resposta

| # | Pergunta | Resposta apoiada nos resultados | Onde |
|---|---|---|---|
| 1 | Se o DQN não funciona, qual é a contribuição? | Auditoria do Q-MCH, protocolo de avaliação, resultado negativo **com mecanismo**, regra do pai como fator dominante e evidência de que a seleção tem valor com o AP. | 1.5, 6.2, 6.3 |
| 2 | Como saber que o artigo misturou β e 2β+1? | Quatro evidências: 52/52 valores ímpares nas colunas Original e Cuthill (Q-MCH: 12/26); K₆₆ (131 = 2·65+1); Cuthill = 2β_RCM+1 em 10/26; Original = banda inicial reproduzida em 26/26. | 5.2.1 |
| 3 | O RCM é mesmo o estado da prática? | É o descrito pelo survey (gonzaga2025) e implementado em MATLAB, SciPy, NetworkX e Boost. | 2.1 |
| 4 | Por que RCM do SciPy num estudo e do NetworkX em outro? | Os Estudos I a III usaram o SciPy; os IV e V, o NetworkX (que coincide com o manuscrito). Divergem em algumas malhas. Recalcular o Estudo I com o NetworkX é a primeira ação da Frente 1. | 4.9, 5.7.3 |
| 5 | Uma execução por instância basta? | Não. Por isso os Estudos III a V usam 3 e 30 sementes. | 5.3, 6.4 |
| 6 | O DQN foi mal ajustado? | Ver lacuna 4. | 5.6.5, 6.5 |
| 7 | Por que o AP funciona e o UCB1 não? | O AP depende só da ordem das estimativas; no UCB1, o bônus domina as diferenças entre recompensas normalizadas (entropia 1,000). Confundimento reconhecido. | 5.6.3 |
| 8 | O GapClosed é confiável? | Não sozinho: muda de sinal com o critério do SBS e explode quando o gap SBS–VBS é pequeno; por isso o excesso sobre o VBS é reportado junto. | 5.5.4, 5.6.1 |
| 9 | Qual a relevância prática, se o RCM é bom e barato? | No survey, vence o RCM em 21/22 (`boyd1`: −48,3%), mas com custo de minutos a uma hora. Efeito no resolvedor ainda não medido. | 5.2.3, 6.5 |
| 10 | Por que não comparar com metaheurísticas? | O critério de parada foi o número de construções. Frente 4. | 5.2.3 |
| 11 | H3 e H4 não foram formuladas depois de ver os dados? | Sim, a partir do Estudo IV, e o texto declara isso; foram testadas no Estudo V, com experimentos novos. | 1.3 |
| 12 | Como η² = 62% convive com ganho mediano de 0,1%? | Efeito sistemático (acima dos 29% esperados ao acaso), mas pequeno em magnitude. | 5.4 |
| 13 | Qual a ligação com a Ciência da Computação? | Algoritmos em grafos, otimização combinatória, aprendizado por reforço e metodologia experimental de algoritmos (Hooker, 1995). | 1.5, 6.3 |
| 14 | Qual o custo das centralidades em grafos grandes? | Intermediação O(nm): 112 s em `lshp1882`; no survey, `lp1` levou 3.792 s. Com a regra do pai, as centralidades quase não importam. | 5.2.3, 5.7.3 |
