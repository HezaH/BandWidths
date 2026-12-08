# Relatório analítico: reprodução do artigo ICITS 2026 e extensões E1, E2 e E3

*A Matched-Budget Assessment of DQN Centrality Selection for Matrix Bandwidth Minimization*
(`2026-ICITS-Peru-3/samplepaper.tex`)

Pipeline concluído em 04/12/2026 (`pipeline_icits.py`, base SBPO, 13 instâncias HB, 30 sementes, orçamento de
5.400 construções por execução). Ao todo foram 12.120 execuções, 6.060 com a construção do artigo e 6.060 com
a ordem do pai.

---

## 1. Resumo executivo

1. **A resposta do artigo à primeira pergunta se reproduz.** O DQN não seleciona melhor que a seleção
   aleatória sob o mesmo orçamento. Ele não é significativamente melhor que o Random em nenhuma instância e
   fica atrás de Katz, Degree e Random no ranking de Friedman. O teste de equivalência (TOST), que o artigo
   não fez, mostra mais do que ausência de diferença: **DQN e Random são equivalentes** dentro de uma margem
   de 1 unidade (ou 1%) em 9 das 10 instâncias discriminantes.
2. **A resposta à segunda pergunta também se reproduz.** O início pseudo-periférico (PP) melhora todas as
   malhas e piora as demais famílias sob os dois seletores, e o fator residual de 1,45 a 1,50 frente ao RCM
   nas maiores malhas permanece.
3. **A hipótese central da conclusão se confirma, e com folga (E1).** Trocar a ordenação global por
   centralidade pela **ordem do pai** dentro de cada nível reduz a banda do DQN em 16% a 36%. Com isso, o
   método fica **abaixo do RCM, na média, em todas as 10 instâncias discriminantes** (razão de 0,85 a 0,99) e
   nunca pior que o RCM em nenhuma semente. A ordem dentro dos níveis explica o fator de 1,5. O seletor não
   explica.
4. **Reescalar a recompensa (E2) não muda nada.** Nenhum método muda de forma significativa com
   empate = 0,5/B0. O levantamento próprio mostra por quê: na construção do artigo, os empates são só 0,1% a
   3% das decisões, então o mecanismo que o artigo aponta como principal ameaça quase não atua.
5. **Um bandit simples resolve a seleção que o DQN não resolve (E3).** O adaptive pursuit fecha **75% do gap
   SBS–VBS** (IC 95%: 59% a 90%), contra 8% do DQN e 6% do Random. É o melhor rank médio de Friedman, supera o
   DQN e o Random de forma significativa em bcsstk01 e shl_0 e nunca é significativamente pior que eles.
6. **Levantamento próprio, mecanismo da falha do DQN.** Nas malhas, 90% a 97% da recompensa positiva de uma
   execução vem de **uma única transição**: a primeira decisão, quando a banda cai de B0 (~1.000) para ~60. A
   ação dessa decisão é sorteada (ε = 1), e a política gulosa final acaba presa a ela em 27% a 47% das
   sementes, contra 14% esperados ao acaso. Na fase gulosa, o DQN escolhe a melhor centralidade fixa em
   **14,8%** das decisões, o mesmo que o acaso (1/7 = 14,3%). O AP escolhe em 40%.
7. **Com a ordem do pai, a seleção perde quase toda a importância.** A diferença entre as centralidades fixas
   cai de 6,5–8,2% para 0,4–1,7% nas malhas. Todos os seletores ficam equivalentes, e o GapClosed passa a ser
   uma métrica mal condicionada (gap quase nulo).

---

## 2. Escopo, dados e protocolo

| Item | Valor |
|---|---|
| Instâncias | 13 do grupo HB (4 bcsstk, 6 malhas lshp, bp_0, bp_200, shl_0); 10 discriminantes (bcsstk04, 05 e 06 retornam B0 em todas as sementes) |
| Sementes | 30, pareadas entre métodos |
| Orçamento | 300 decisões de treino + 60 gulosas, 15 construções por decisão (5.400 construções) |
| Construções | **artigo** (níveis ordenados globalmente por centralidade, RCL α = 0,3) e **pai** (E1, ordem do pai dentro do nível) |
| Métodos | DQN, Random, 7 centralidades fixas, DQN-PP e Random-PP (ablação), UCB1 e AP (E3), versões E2 de DQN, UCB1 e AP |
| Estatística | Wilcoxon pareado bilateral (aproximação normal, zeros removidos, sem correção de continuidade), Holm, Friedman, mais bootstrap pareado (2.000 reamostragens das sementes) e TOST pareado |
| Plataforma | Máquina local Windows, 12 núcleos lógicos (o artigo usou VMs Ubuntu do GitHub com 4 vCPUs) |

Os resultados brutos estão em `icits2026/results` (construção do artigo) e
`icits2026/results_sbpo_parent` (E1). Cada pasta tem `runs.csv`, `decisions.csv`, `report_icits.html` e
`tables/` (os `decisions.csv`, ~130 MB cada, ficam fora do git). As tabelas e figuras deste relatório estão em `icits2026/analise/` e são geradas por
`icits2026/analise_icits.py` (comando no Apêndice A).

> **Sobre o Holm.** O artigo ajusta, em cada instância, os dois p-valores (DQN–Random e DQN–SBS). A tabela 4
> do `report_icits` segue o artigo. Nas comparações novas deste relatório (bandits, E2, TOST), o Holm é
> aplicado **entre as 10 instâncias**, que é mais conservador e controla o erro na família que de fato se
> examina.

---

## 3. Pergunta 1 do artigo: o DQN agrega valor além da diversificação?

### 3.1 Desempenho médio (Tabela 3 reproduzida)

| Instância | B0 | RCM | DQN | Random | SBS (Katz) | VBS (centralidade) |
|---|---:|---:|---:|---:|---:|---|
| bcsstk01 | 35 | 26 | 26.27±0.52 | 26.50±0.57 | 26.20±0.48 | 25.80±0.55 (Eigenvector) |
| bp_0 | 820 | 422 | 573.13±2.90 | 572.57±4.15 | 573.20±3.76 | 572.27±2.46 (Closeness) |
| bp_200 | 820 | 506 | 599.33±5.54 | 600.53±5.06 | 597.97±4.04 | 597.10±4.53 (Harmonic) |
| lshp265 | 256 | 18 | 24.93±0.69 | 24.80±0.61 | 25.40±0.50 | 24.37±0.49 (Degree) |
| lshp406 | 394 | 22 | 31.43±0.57 | 31.00±0.53 | 31.83±0.46 | 30.63±0.49 (Degree) |
| lshp1009 | 991 | 34 | 50.90±0.61 | 50.73±0.69 | 50.13±0.57 | 50.13±0.57 (Katz) |
| lshp1270 | 1250 | 38 | 57.83±0.59 | 57.80±0.71 | 56.83±0.75 | 56.83±0.75 (Katz) |
| lshp1561 | 1539 | 42 | 64.07±0.83 | 63.93±0.58 | 63.47±0.63 | 63.47±0.63 (Katz) |
| lshp1882 | 1858 | 46 | 70.93±0.64 | 71.10±0.76 | 70.27±0.52 | 70.27±0.52 (Katz) |
| shl_0 | 661 | 424 | 497.47±9.29 | 494.33±9.75 | 502.03±6.04 | 483.60±5.16 (Eigenvector) |

Em relação ao artigo, a diferença mediana das médias é de 0,15% e a máxima de 0,89% (SBS em bcsstk01), dentro
do ruído entre sementes. A centralidade VBS muda com a família, como o artigo afirma. As únicas trocas são em
bp_0 (Closeness aqui, Harmonic no artigo) e bp_200 (Harmonic aqui, Closeness no artigo), cujas médias diferem
em menos de 1 unidade.

### 3.2 Ranking global (Friedman)

| Conjunto | χ²_F | p | Ranks médios (melhor → pior) |
|---|---:|---:|---|
| DQN, Random, 7 fixas | 46.26 | 2.1×10⁻⁷ | Katz 3.31, Degree 3.46, **Random 3.62, DQN 3.92**, Closeness 4.62, Eigenvector 5.62, Harmonic 5.77, PageRank 7.23, Betweenness 7.46 |
| + UCB1 e AP | 54.96 | 3.2×10⁻⁸ | **AP 3.88**, Katz 4.23, Degree 4.38, Random 4.69, UCB1 4.85, **DQN 5.35**, … |

O artigo relatava χ²_F = 52,21 com Degree 3,27, Katz 3,31, Random 3,35 e DQN 4,08. A conclusão é a mesma:
o teste rejeita a igualdade, mas a diferença não favorece o DQN. Com os bandits incluídos, o DQN cai para o
6º lugar, atrás do UCB1 e do Random.

### 3.3 Comparações pareadas e equivalência

Nenhuma comparação mostra o DQN significativamente melhor que o Random. Com o Holm do artigo, ele é pior em
lshp406 (W/T/L 5/10/15, p_H = 0,016). Com o Holm entre as 10 instâncias, não há diferença significativa em
nenhuma.

Como o artigo reconhece, ausência de diferença não é equivalência. O **TOST** pareado testa equivalência com
margem δ = max(1 unidade, 1% da banda VBS):

| Instância | DQN − Random (média) | δ | p_H (Wilcoxon) | p_H (TOST) | Conclusão |
|---|---:|---:|---:|---:|---|
| bcsstk01 | −0.23 | 1.00 | 1.000 | <0.001 | equivalentes |
| bp_0 | +0.57 | 5.72 | 1.000 | <0.001 | equivalentes |
| bp_200 | −1.20 | 5.97 | 1.000 | 0.003 | equivalentes |
| lshp265 | +0.13 | 1.00 | 1.000 | <0.001 | equivalentes |
| lshp406 | +0.43 | 1.00 | 0.155 | 0.003 | equivalentes |
| lshp1009 | +0.17 | 1.00 | 1.000 | <0.001 | equivalentes |
| lshp1270 | +0.03 | 1.00 | 1.000 | <0.001 | equivalentes |
| lshp1561 | +0.13 | 1.00 | 1.000 | <0.001 | equivalentes |
| lshp1882 | −0.17 | 1.00 | 1.000 | <0.001 | equivalentes |
| shl_0 | +3.13 | 4.84 | 1.000 | 0.261 | inconclusivo (σ ≈ 9) |

**Isso fortalece a afirmação do artigo.** Em 9 de 10 instâncias, o DQN e a seleção aleatória são
*praticamente equivalentes*, e não apenas "não diferentes". Na construção do pai (E1), a equivalência vale nas
10.

### 3.4 GapClosed e a incerteza que o artigo não mostra

![GapClosed com IC 95%](fig2_gapclosed_ic.png)

| Método | GapClosed | IC 95% (bootstrap das sementes) | Sem 1 instância (mín–máx) | Excesso médio sobre o VBS |
|---|---:|---|---|---:|
| DQN | 8.1% | −15.8% a 29.7% | −14.4% a 15.7% | 1.53% |
| Random | 6.3% | −13.5% a 22.4% | −41.5% a 31.3% | 1.34% |
| UCB1 | 19.2% | −1.3% a 36.4% | 1.5% a 25.0% | 1.30% |
| **AP** | **74.7%** | **59.1% a 90.0%** | **54.9% a 80.3%** | **0.72%** |
| DQN (E2) | 6.6% | −19.4% a 27.1% | −28.8% a 16.4% | 1.65% |
| UCB1 (E2) | 6.4% | −13.2% a 22.7% | −28.5% a 18.6% | 1.45% |
| AP (E2) | 67.9% | 48.8% a 86.1% | 41.0% a 72.3% | 0.83% |

O artigo relata DQN = 2,2% e Random ≈ −19%. Os dois valores caem dentro dos intervalos acima. A leitura
qualitativa (nenhum dos dois captura parte relevante do gap) é robusta. O **contraste numérico entre DQN e
Random não é**: os intervalos se sobrepõem quase por inteiro, e tirar uma única instância (shl_0, que
concentra ~69% do gap) leva o Random de −42% a +31%. Recomendo que o artigo mostre o IC, ou que reporte também
o excesso médio sobre o VBS, que é mais estável e não depende de uma instância só.

### 3.5 O que a política do DQN aprende

![Escolha da centralidade VBS na fase gulosa](fig3_escolha_vbs.png)

| Seletor (fase gulosa, 10 instâncias) | % decisões na centralidade VBS | Fração da ação mais usada | Nº médio de ações distintas |
|---|---:|---:|---:|
| DQN | 14.8% | 87.4% | 1.60 |
| DQN (E2) | 15.9% | 87.5% | 1.64 |
| UCB1 | 29.7% | 100% | 1.00 |
| AP | 40.0% | 100% | 1.00 |
| Random | 13.7% | 21.7% | 7.00 |

O DQN **converge**: na fase gulosa, usa praticamente uma única ação (87% das decisões). Mas a ação que ele
escolhe é a melhor centralidade fixa tão raramente quanto um sorteio (14,8% contra 14,3%). Os bandits também
convergem para uma ação, e ela é a melhor duas a três vezes mais vezes. A seção 6.1 identifica a causa.

### 3.6 Veredito sobre a Pergunta 1

**Confirmada e reforçada.** O DQN não agrega valor sobre a diversificação aleatória: ele é equivalente ao
Random, fica atrás da melhor centralidade fixa e escolhe a melhor ação no nível do acaso. O E3 acrescenta um
dado novo: **o problema não é que a seleção seja inútil**. Um seletor adaptativo simples (AP) captura três
quartos do benefício possível. A falha é do DQN nesta formulação, não da ideia de selecionar.

---

## 4. Pergunta 2 do artigo: de onde vêm os ganhos?

### 4.1 Ablação 2×2 (Tabela 5 reproduzida)

| Instância | DQN | DQN-PP | Random | Random-PP | W/T/L (DQN-PP × Random-PP) | p_H |
|---|---:|---:|---:|---:|---|---:|
| bcsstk01 | 26.27 | 27.57 | 26.50 | 27.60 | 6/19/5 | 1.0 |
| bp_0 | 573.13 | 596.60±23.6 | 572.57 | 596.67±22.6 | 13/2/15 | 1.0 |
| bp_200 | 599.33 | 618.83 | 600.53 | 619.03 | 9/10/11 | 1.0 |
| lshp265 | 24.93 | **24.00** | 24.80 | **24.03** | 2/27/1 | 1.0 |
| lshp406 | 31.43 | **30.10** | 31.00 | **30.17** | 4/24/2 | 1.0 |
| lshp1009 | 50.90 | **49.47** | 50.73 | **49.57** | 6/21/3 | 1.0 |
| lshp1270 | 57.83 | **56.20** | 57.80 | **56.23** | 7/16/7 | 1.0 |
| lshp1561 | 64.07 | **62.47** | 63.93 | **62.53** | 7/18/5 | 1.0 |
| lshp1882 | 70.93 | **69.10** | 71.10 | **69.07** | 6/18/6 | 1.0 |
| shl_0 | 497.47 | 533.40 | 494.33 | 535.37 | 15/3/12 | 1.0 |

- **Malhas:** o início PP reduz a banda em 2,2% a 4,2% (artigo: 2,5% a 4,4%) sob os dois seletores.
- **Outras famílias:** o início PP aumenta a banda em 3,1% a 8,3% (artigo: 5,3% a 10,0%).
- **DQN-PP × Random-PP:** nenhuma diferença (todos os p_H = 1,0; artigo: p_H ≥ 0,317).
- **Fator residual frente ao RCM nas 4 maiores malhas:** 1,45 a 1,50, igual ao artigo.

**Divergência a registrar: bp_0 e bp_200 com início PP.** Aqui o desvio-padrão é de 23,6 e 12,9, contra 3,0 e
6,2 no artigo, e a média de bp_0 é 32 unidades menor (596,6 contra 629,0). A distribuição das 30 sementes vai
de 559 a 634, larga e sem um pico claro. A implementação atual sorteia o conjunto de vértices
pseudo-periféricos **a cada execução** (`_peripheral_pool_cache`, descartado em `reset_random_caches`). Nas
matrizes BP, a qualidade desses vértices varia muito, o que é a explicação mais provável. Vale confirmar se o
código original do artigo fixava o vértice PP por instância. A direção do efeito (piora fora das malhas) não
muda.

### 4.2 A hipótese do artigo, testada (E1)

O artigo termina apontando a ordem dentro dos níveis como "causa remanescente mais plausível" do fator de 1,5.
O E1 testa exatamente isso:

![Construção versus RCM](fig1_construcao_vs_rcm.png)

| Instância | RCM | DQN (artigo) | DQN (pai, E1) | Variação | DQN E1 / RCM | Sementes E1 < RCM | Sementes E1 = RCM | Melhor E1 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| bcsstk01 | 26 | 26.27 | **22.00** | −16.2% | 0.85 | 100% | 0% | 22 |
| bp_0 | 422 | 573.13 | **398.70** | −30.4% | 0.94 | 100% | 0% | 387 |
| bp_200 | 506 | 599.33 | **443.60** | −26.0% | 0.88 | 100% | 0% | 433 |
| lshp265 | 18 | 24.93 | **17.00** | −31.8% | 0.94 | 100% | 0% | 17 |
| lshp406 | 22 | 31.43 | **21.00** | −33.2% | 0.95 | 100% | 0% | 21 |
| lshp1009 | 34 | 50.90 | **33.40** | −34.4% | 0.98 | 60% | 40% | 33 |
| lshp1270 | 38 | 57.83 | **37.70** | −34.8% | 0.99 | 30% | 70% | 37 |
| lshp1561 | 42 | 64.07 | **41.67** | −35.0% | 0.99 | 33% | 67% | 41 |
| lshp1882 | 46 | 70.93 | **45.70** | −35.6% | 0.99 | 30% | 70% | 45 |
| shl_0 | 424 | 497.47 | **404.93** | −18.6% | 0.96 | 100% | 0% | 402 |

**A hipótese se confirma de forma inequívoca.** Com a ordem do pai, o DQN nunca fica acima do RCM em nenhuma
semente das 10 instâncias discriminantes, e nas famílias BP e SHL a diferença é grande (até −14% em bp_200).
O fator de 1,5 era da ordenação global por centralidade, que quebra a proximidade entre vizinhos que o
Cuthill–McKee preserva.

**Cuidado na leitura:** o RCM é uma única ordenação determinística, enquanto o método usa 5.400 construções
aleatorizadas. Vencer o RCM aqui mostra que a construção corrigida alcança e supera a referência clássica com
um orçamento de multi-start. Não mostra superioridade com custo igual.

Com a ordem do pai, o início PP continua ajudando nas malhas, agora pouco (33,40 → 33,00 em lshp1009), e
continua piorando as outras famílias (bp_0 398,7 → 423,7, +6,3%; bcsstk01 22,0 → 24,5). O padrão da ablação é
estável entre as construções.

### 4.3 Veredito sobre a Pergunta 2

**Confirmada e completada.** Os ganhos vêm da construção, não do seletor, em duas camadas. O início PP explica
de 2% a 4% nas malhas, como o artigo mostra. A ordem dentro dos níveis explica de 16% a 36% e fecha
inteiramente a distância para o RCM, o que o artigo só conjecturava.

---

## 5. Extensões propostas na conclusão do artigo

### 5.1 E2: recompensa reescalada (empate = 0,5/B0)

| Comparação (10 instâncias, Holm entre instâncias) | Instâncias com diferença significativa | GapClosed |
|---|---|---|
| DQN (E2) × DQN | nenhuma (menor p_H = 0,49) | 6.6% contra 8.1% |
| AP (E2) × AP | nenhuma (todos os p_H = 1,0) | 67.9% contra 74.7% |
| UCB1 (E2) × UCB1 | — | 6.4% contra 19.2% |

**A reescala não muda o resultado.** O artigo trata a escala da recompensa como a principal ameaça à validade
("o agente é recompensado mais por reproduzir o incumbente do que por melhorá-lo"). Os dados mostram que essa
ameaça tem pouco alcance na construção do artigo:

| Construção do artigo, treino do DQN | bcsstk01 | bp_0 / bp_200 | malhas | shl_0 |
|---|---:|---:|---:|---:|
| % decisões que empatam com o incumbente | 3.2% | 0.2% | 0.9–2.6% | 0.1% |
| % da recompensa positiva vinda de empates | 27.7% | 2.1% | 2.7–7.9% | 1.5% |

Os empates são raros porque, depois das primeiras decisões, quase toda decisão retorna uma banda **pior** que o
incumbente (95% a 98%). Mudar o valor do empate mexe num termo que quase nunca é acionado. A seção 6.1 mostra
qual termo de fato domina.

### 5.2 E3: bandits (UCB1 e adaptive pursuit)

| Comparação pareada do AP (Holm entre as 10 instâncias) | Significativamente melhor | Significativamente pior |
|---|---|---|
| AP × Random | bcsstk01 (20/8/2, p_H = 0,002), shl_0 (22/0/8, p_H = 0,027) | nenhuma |
| AP × DQN | bcsstk01 (11/18/1, p_H = 0,045), shl_0 (26/1/3, p_H < 0,001) | nenhuma |
| AP × VBS (melhor fixa *a posteriori*) | nenhuma | lshp265 (p_H = 0,006), lshp406 (p_H = 0,026) |

- **O adaptive pursuit** é o único seletor com ganho robusto. Fecha 75% do gap (IC 59–90%, e 55–80% tirando
  qualquer instância), tem o melhor rank de Friedman (3,88, à frente do SBS Katz com 4,23) e fica a 0,72% do
  VBS em média. Ele só perde para o VBS nas duas malhas menores, onde Degree é muito superior às outras
  centralidades.
- **O UCB1** fica no meio do caminho (19%, IC −1% a 36%) e não difere do Random em nenhuma instância.
- **Por que o AP funciona e o DQN não:** a mudança de ação em torno de uma decisão é pequena e ruidosa. O AP
  estima a utilidade de cada ação por média exponencial da recompensa normalizada e concentra a probabilidade na de maior estimativa. O DQN
  tenta aprender uma função de estado sem informação útil sobre o estado (o artigo já notava que a
  formulação é "próxima de um contextual bandit") e com uma recompensa dominada por uma única transição
  (seção 6.1).

Com a ordem do pai, o AP continua o melhor seletor adaptativo (rank 4,65, atrás só de Degree e PageRank), mas
nenhum seletor difere significativamente do Random, porque as centralidades quase não diferem entre si (seção
6.4).

### 5.3 E1: ordem do pai

Ver a seção 4.2. Esta é a extensão de maior impacto, com uma ordem de grandeza a mais de ganho do que
qualquer mudança no seletor.

---

## 6. Levantamento próprio

### 6.1 Uma transição domina o aprendizado do DQN

A recompensa de melhoria é normalizada por B0, a banda da ordenação original do arquivo. Na **primeira
decisão**, a construção leva a banda de B0 (ex.: 1.858 em lshp1882) para ~75, e a recompensa dessa única
transição é ≈ 0,96. Todas as transições seguintes ficam abaixo de 0,01 em valor absoluto.

| Construção do artigo | % da recompensa positiva vinda da 1ª decisão | % da recompensa absoluta vinda da 1ª decisão | % sementes em que a ação gulosa dominante = ação da 1ª decisão |
|---|---:|---:|---:|
| lshp265, lshp406 | 90–93% | 72–77% | 33% |
| lshp1009 a lshp1882 | 95–97% | 85–88% | 27–47% |
| bp_0, bp_200 | 72–73% | 16–17% | 3–7% |
| shl_0 | 39% | 4% | 7% |
| bcsstk01 | 32% | 6% | 3% |
| *Acaso* | — | — | *14.3%* |

Como ε começa em 1, a ação da primeira decisão é **sorteada**. Nas malhas, essa transição representa mais de
85% de todo o sinal de recompensa que entra no replay buffer, e a política gulosa final fica presa a ela em até
47% das sementes, três vezes o esperado ao acaso. Nas famílias BP e SHL o efeito some, porque as construções
oscilam dezenas de unidades e as penalidades acumuladas pesam mais.

**Consequências:**

1. Esse mecanismo explica a seção 3.5. O DQN converge para uma ação (87% das decisões gulosas), mas essa ação
   é escolhida em boa parte pelo sorteio inicial, não pelo desempenho.
2. O E2 não pode corrigir isso, porque muda o empate e não a normalização das melhorias. De fato, com o E2 a
   fração da recompensa positiva vinda da 1ª decisão **sobe** para 97–99% nas malhas.
3. A ameaça à validade que o artigo destaca (empate valendo mais que melhorias pequenas) é real no papel, mas
   secundária na prática. **A ameaça dominante é a normalização por B0 combinada com um incumbente inicial
   igual a B0.**

**Correções sugeridas** para testar antes de qualquer aumento de complexidade do modelo:
- iniciar o incumbente com uma construção (ou com o RCM) em vez de B0;
- normalizar a melhoria pelo incumbente corrente, (B*ₜ₋₁ − Bₜ)/B*ₜ₋₁, ou pelo B₁;
- descartar a primeira transição do replay, ou recortar a recompensa (*reward clipping*).

### 6.2 Os empates só passam a importar com a ordem do pai

| Construção do pai, treino do DQN | malhas maiores (1009–1882) | lshp265 / lshp406 | bp, shl |
|---|---:|---:|---:|
| % decisões que empatam | 47–72% | 12–22% | 0.2–1.8% |
| % da recompensa positiva vinda de empates | 59–69% | 28–41% | 1–12% |

Com a construção corrigida, as malhas chegam rápido a um platô (RCM ± 1), e a maioria das decisões empata. A
ameaça da escala da recompensa, irrelevante na construção do artigo, **passa a valer aqui**. Mas, como as
centralidades quase não diferem nesse regime (seção 6.4), não há o que aprender, qualquer que seja a
recompensa.

### 6.3 Convergência: o orçamento excede o necessário

| Seletor | Última melhoria do incumbente (mediana / p90) | % do ganho (após a 1ª decisão) obtido até a decisão 60 | % execuções que melhoram na fase gulosa (> 300) |
|---|---|---:|---:|
| **Construção do artigo** | | | |
| DQN | 116 / 293 | 81% | 7.7% |
| Random | 140 / 311 | 81% | 12.0% |
| AP | 127 / 310 | 83% | 11.7% |
| Katz (SBS) | 109 / 303 | 83% | 10.7% |
| **Ordem do pai** | | | |
| DQN | 28 / 267 | 78% | 5.0% |
| Random | 37 / 270 | 79% | 7.7% |
| AP | 39 / 260 | 78% | 5.3% |

Com a construção do artigo, 80% do ganho sai nas primeiras 60 decisões (1/6 do orçamento). Com a ordem do pai,
metade das execuções já não melhora depois da decisão ~30. A fase gulosa melhora o resultado em 23 de 390
execuções do DQN (artigo: 20 de 390). Para uma versão futura, um orçamento menor (ou um critério de parada por
estagnação) reduziria o custo sem perda de qualidade, e deixaria mais orçamento para comparar seletores em
mais instâncias.

### 6.4 Com a ordem do pai, a escolha da centralidade quase não importa

A diferença entre a melhor e a pior centralidade fixa cai de 6,5–8,2% para 0,4–1,7% nas malhas, e de 15,2%
para 4,5% em bcsstk01. Só bp_0 aumenta (0,8% → 4,5%). Nesse regime:

- O Friedman ainda rejeita a igualdade (χ²_F = 32,0, p = 9,3×10⁻⁵), com Degree (3,35) e PageRank (3,46) à
  frente do Random (4,15) e do DQN (4,42).
- O SBS passa a ser **Degree**, e o DQN é significativamente pior que ele em bp_0 (p_H = 0,003) e shl_0
  (p_H = 0,033).
- **O GapClosed fica mal condicionado.** Com SBS ≈ VBS, o denominador é quase zero, e todos os seletores dão
  valores entre −119% e −177%, com IC inteiramente negativo. Isso diz só que todos ficam um pouco atrás do
  SBS. O excesso sobre o VBS (0,23% a 0,35%) é a métrica adequada nesse caso.

Isso desloca a pergunta de pesquisa: **com a construção corrigida, a seleção adaptativa de centralidades tem
pouco espaço para agregar valor nestas instâncias.** O potencial da seleção precisa ser reavaliado em
instâncias maiores e mais heterogêneas (base survey).

### 6.5 Instâncias não discriminantes (bcsstk04, 05 e 06)

| Instância | B0 | RCM | Menor banda de uma construção (artigo) | Menor banda de uma construção (pai) |
|---|---:|---:|---:|---:|
| bcsstk04 | 47 | 54 | 61 | 60 |
| bcsstk05 | 28 | 24 | 28 | 28 |
| bcsstk06 | 47 | 50 | 71 | 50 |

Em bcsstk04 e bcsstk06, a ordenação original já é melhor que o RCM e que qualquer construção, então todos os
métodos devolvem B0. **bcsstk05 é um caso à parte e merece menção:** o RCM chega a 24, mas nenhuma das ~4,5
milhões de construções (das duas variantes) passa de 28. É a única instância em que a construção com a ordem do pai
continua pior que o RCM, provavelmente pelo início ponderado por centralidade. A ablação PP não incluiu
bcsstk05. Rodá-la com a ordem do pai é um teste barato e informativo.

### 6.6 Tempo de execução

As etapas rodaram em momentos diferentes e com cargas de paralelismo diferentes (DQN mediana 21 s, Random
22 s, DQN-PP 35 s, Random-PP 29 s). Por isso, **esta reprodução não permite verificar** o custo adicional de
5,4% a 6,2% que o artigo atribui ao aprendizado. Para isso, seria preciso rodar DQN e Random intercalados, na
mesma máquina e com a mesma carga.

---

## 7. Fidelidade da reprodução, afirmação por afirmação

| # | Afirmação do artigo | Artigo | Reprodução | Veredito |
|---|---|---|---|---|
| 1 | Instâncias (B0 e RCM) | Tab. 3 | 13/13 idênticos | **Robusta** |
| 2 | Médias de DQN, Random, SBS e VBS | Tab. 3 | diferença mediana 0,15%, máx. 0,89% | **Robusta** |
| 3 | SBS = Katz | rank 2,50 | rank 2,46 | **Robusta** |
| 4 | Friedman rejeita; Degree, Katz e Random à frente do DQN | χ² = 52,2 | χ² = 46,3; mesma ordem (Katz/Degree trocam) | **Robusta** |
| 5 | DQN não é melhor que o Random | pior em bp_200 e lshp1009 | pior só em lshp406 (Holm do artigo); nenhuma com Holm entre instâncias; equivalente em 9/10 (TOST) | **Robusta na conclusão, frágil nos detalhes**: quais instâncias dão significância muda entre execuções |
| 6 | DQN × SBS | pior em bp_200 e nas 4 maiores malhas; melhor em lshp406 e shl_0 | pior nas 4 maiores malhas; melhor em lshp265 e lshp406; bp_200 e shl_0 não significativos | **Parcial**: as malhas grandes e lshp406 se repetem |
| 7 | GapClosed DQN 2,2%, Random ≈ −19% | — | 8,1% (IC −16 a 30) e 6,3% (IC −13 a 22) | **Robusta na conclusão** (nenhum captura o gap); **os números e o contraste DQN × Random não são** |
| 8 | Fase gulosa quase nunca melhora | 20/390 | 23/390 | **Robusta** |
| 9 | PP melhora todas as malhas | −2,5 a −4,4% | −2,2 a −4,2% | **Robusta** |
| 10 | PP piora as demais famílias | +5,3 a +10,0% | +3,1 a +8,3% | **Robusta na direção**; magnitude menor; variância alta em bp |
| 11 | DQN-PP = Random-PP | p_H ≥ 0,317 | p_H = 1,0 em todas | **Robusta** |
| 12 | Fator residual frente ao RCM | 1,45–1,50 | 1,45–1,50 | **Robusta** |
| 13 | Ordem dentro do nível é a causa provável | conjectura | E1: −16% a −36%, abaixo do RCM | **Confirmada** |
| 14 | Aprender custa pouco em tempo | +5,4% / +6,2% | não comparável (cargas diferentes) | **Não verificável aqui** |

As diferenças numéricas vêm da plataforma (Windows local × Ubuntu em VMs do GitHub) e das versões das
bibliotecas, que mudam as trajetórias estocásticas mesmo com as mesmas sementes.

---

## 8. Implicações para o artigo e para a dissertação

**O que manter.** A tese central (sem Random com orçamento igual e sem o gap SBS–VBS, os ganhos nas malhas
seriam creditados ao aprendizado) sai fortalecida. Todas as conclusões qualitativas se reproduzem.

**O que ajustar no texto:**
1. Trocar "não significativamente diferente" por **"equivalente (TOST, δ = 1 unidade ou 1%)"** no DQN × Random
   e no DQN-PP × Random-PP. Isso responde à ameaça que o próprio artigo levanta.
2. Mostrar o **IC do GapClosed**, ou não contrastar DQN (2,2%) com Random (−19%): a diferença está dentro do
   ruído entre sementes.
3. Rever a ênfase na escala do empate como **principal** ameaça. Os empates são 0,1–3% das decisões, e a
   ameaça dominante é a normalização por B0 com o incumbente inicial em B0 (seção 6.1).
4. Explicitar que o Holm é por instância (família de 2 testes) ou passar a aplicá-lo entre as instâncias.
5. Registrar por que bcsstk04/06 não discriminam (a ordenação original já vence o RCM e todas as construções)
   e que bcsstk05 é um contraexemplo em que o RCM é melhor.

**Material novo para a dissertação ou um artigo de continuação:**
- **E1** é um resultado positivo forte: uma construção multi-start guiada por centralidade, com a ordem do
  pai, supera o RCM em todas as instâncias discriminantes.
- **E3** mostra que a seleção *tem* valor quando o seletor é adequado ao problema (AP: 75% do gap), o que
  qualifica o resultado negativo do DQN.
- **6.1** dá um mecanismo concreto e testável para a falha do DQN, mais específico que "a recompensa favorece
  empates".
- **6.4** levanta a pergunta seguinte: com a construção corrigida, ainda há espaço para seleção? A resposta
  depende de instâncias mais heterogêneas.

---

## 9. Ameaças à validade desta análise

- **Base pequena:** são 13 instâncias de 4 famílias, e só 10 discriminam. As conclusões sobre E1 e E3 valem
  para essas famílias.
- **Orçamento assimétrico no E1 × RCM:** são 5.400 construções contra uma ordenação determinística (seção 4.2).
- **Hiperparâmetros dos bandits:** o UCB1 (c = 1) e o AP (α = β = 0,8, P_min = 0,1/7) usam
  valores fixos de `bandits.py`, sem ajuste. O resultado
  do AP é conservador nesse sentido, mas o do UCB1 pode estar subestimado.
- **Margem do TOST:** δ = max(1, 1% do VBS) é uma escolha de relevância prática. Com δ menor que 1 unidade,
  a equivalência não se sustenta nas instâncias pequenas, onde a banda é inteira.
- **Múltiplas comparações:** este relatório examina muitas tabelas. O Holm controla o erro dentro de cada
  tabela, mas não entre elas. Os achados principais (E1, AP, 6.1) têm efeitos grandes e não dependem de
  p-valores na fronteira.
- **Causa do bp_0 com PP:** a explicação (vértice PP sorteado por execução) é uma hipótese, não foi
  verificada contra o código original.

---

## 10. Próximos passos recomendados (em ordem de custo-benefício)

1. **Corrigir a recompensa e o incumbente inicial** (seção 6.1) e rodar de novo só o DQN nas duas construções
   (~1 h com 12 processos). É o teste mais direto de se o DQN pode aprender.
2. **Ablação PP com a ordem do pai incluindo bcsstk05** (minutos).
3. **Reduzir o orçamento** para 60–120 decisões e verificar se a qualidade se mantém (seção 6.3). Isso libera
   orçamento para a base survey.
4. **Base survey com a ordem do pai**: testar se a seleção volta a ter espaço (seção 6.4) em instâncias
   maiores e mais heterogêneas.
5. Treinar o DQN **entre instâncias**, com características do grafo no estado, como sugere o artigo, só
   depois dos itens 1 a 4.

---

## Apêndice A: reprodução desta análise

A partir de `article_code`:

```bash
# relatórios padrão (já gerados pelo pipeline em cada pasta de resultados)
C:/Python311/python icits2026/report_icits.py --results-dir icits2026/results
C:/Python311/python icits2026/report_icits.py --results-dir icits2026/results_sbpo_parent

# análises complementares e figuras deste relatório (lê icits2026/results e icits2026/results_sbpo_parent)
C:/Python311/python icits2026/analise_icits.py
```

## Apêndice B: arquivos em `icits2026/analise/`

| Arquivo | Conteúdo |
|---|---|
| `friedman.csv` | Friedman nas duas construções, com e sem bandits |
| `gap_artigo.csv`, `gap_pai.csv` | GapClosed com IC bootstrap, sensibilidade a cada instância e excesso sobre o VBS |
| `dqn_vs_random_tost.csv`, `dqn_vs_random_tost_pai.csv` | Wilcoxon + TOST, DQN × Random |
| `ap_vs_random.csv`, `ap_vs_dqn.csv`, `ap_vs_vbs.csv`, `ucb1_vs_random.csv` | Comparações pareadas do E3 |
| `e2_dqn.csv`, `e2_ap.csv` | Efeito da recompensa reescalada |
| `e1_vs_rcm.csv` | Ordem do pai frente ao RCM e à construção do artigo |
| `politica_artigo.csv`, `politica_pai.csv` | Comportamento das políticas na fase gulosa |
| `primeira_decisao_artigo.csv`, `primeira_decisao_pai.csv` | Peso da 1ª decisão e aprisionamento da política |
| `recompensa_dqn_artigo.csv`, `recompensa_dqn_pai.csv` | Composição da recompensa (melhoria, empate, piora) |
| `convergencia_artigo.csv`, `convergencia_pai.csv` | Momento da última melhoria e uso do orçamento |
| `bcsstk_nao_discriminantes.csv` | Por que bcsstk04/05/06 não discriminam |
| `fig1_construcao_vs_rcm.png`, `fig2_gapclosed_ic.png`, `fig3_escolha_vbs.png` | Figuras |
