# Changelog do Grupo

Registro de **quem fez o quê e quando** no Trabalho Prático Final (IA Generativa — UFMG 2026/2).

## Como usar

1. Sempre que terminar uma tarefa (ou parte dela), adicione uma entrada **no topo** da seção [Registro](#registro).
2. Use o formato abaixo. Seja breve, mas diga o que foi feito, onde está e o que falta.
3. Faça commit junto com a sua mudança (ex.: `git commit -m "feat: treina VAE + changelog"`).
4. Antes de começar algo, olhe a seção [Em andamento](#em-andamento) para não duplicar trabalho, e coloque seu nome lá.

### Modelo de entrada

```markdown
### AAAA-MM-DD — Nome
- **Tarefa:** (ex.: Treinamento do VAE)
- **O que foi feito:** ...
- **Arquivos / links:** (ex.: `notebook.ipynb`, seção 3; link do Colab)
- **Resultados:** (ex.: loss final, imagens geradas, observações)
- **Próximos passos / pendências:** ...
```

Tags úteis no título da tarefa: `[dados]`, `[vae]`, `[flow]`, `[sampler]`, `[cfg]`, `[notebook]`, `[slides]`, `[entrega]`, `[docs]`.

---

## Integrantes

| Nome | GitHub | Responsabilidades principais |
| :--- | :--- | :--- |
| Guilherme Martins Dijan Domenico | Gui-Domenico-UFMG | Dados EMNIST-36 + VAE ✅ · CFG (bônus) ✅ · organização do repo |
| João Paulo Lara Pinto | joaopaulolarap | Notebook final: CVAE, análise de β, Flow Φ + samplers ✅ |
| Fábio | | _a combinar_: slides + entrega |

**Grupo 4** na [planilha oficial](https://docs.google.com/spreadsheets/d/1G2pjP_xNPxVwiSrMmVFaKX7bPj9JlPQ13X7mQiDTp4s/edit?usp=sharing).

---

## Em andamento

Coloque seu nome ao pegar uma tarefa; remova quando terminar (e registre no Registro).

| Tarefa (checklist do README) | Responsável | Status |
| :--- | :--- | :--- |
| Cadastrar o grupo na planilha | Grupo 4 | ✅ concluído |
| Dataloader EMNIST (36 classes) | Guilherme | ✅ concluído |
| Arquitetura + treino do VAE (+ análise de β) | Guilherme / João Paulo | ✅ concluído |
| CVAE (VAE condicional) | João Paulo | ✅ concluído |
| Flow Φ(z, t) + sampler Euler/Heun | João Paulo | ✅ concluído (`notebooks/final_task_refactored.ipynb`) |
| (Bônus) Φ(z, t, c) + CFG | Guilherme | ✅ concluído (Seção 9, `results/cfg_flow/`) |
| Rodar *Executar tudo* no Colab (GPU) e salvar com saídas | Guilherme / João Paulo | ✅ concluído (commit `304007e`, com o gráfico de loss do Flow e a Seção 8 com semente) |
| Checkpoints em safetensors + carregar sem treinar | João Paulo / Guilherme | ✅ concluído (`notebooks/*.safetensors`, download automático no Colab) |
| Slides em PDF (15 min) — meta 28/11 | Guilherme | ✅ concluído (`slides/`, 24 slides) |
| Envio do e-mail (até 30/11 23:59) | | ⬜ a fazer |
| Apresentação (01/12, 15 min) | Grupo 4 | ⬜ a fazer |

Status: ⬜ a fazer · 🟨 em andamento · ✅ concluído

---

## Registro

### 2026-11-28 — Guilherme
- **Tarefa:** `[slides]` `[entrega]` Versão final dos slides + roteiro de fala
- **O que foi feito:** `slides/Apresentacao_VAE_Rectified_Flow_EMNIST-36.pdf` substituído pela versão que o grupo enviou (20 slides + 10 de apêndice). Pedido do professor: todos apresentam a mesma quantidade. Os 18 slides de conteúdo ficaram 6 por pessoa: Guilherme 2–7 (visão geral, dados, VAE), João Paulo 8–13 (resultados do VAE, latente, Flow), Fábio 14–19 (CFG, análises, conclusão). Guilherme abre (slide 1) e Fábio fecha (slide 20). Roteiro em inglês em `slides/speaker_script.md` / `.pdf`, com tempo por slide, passagens entre as partes e quem responde cada pergunta do apêndice.
- **Números atualizados nos slides** (checkpoints de 27/11): slide 7, melhor época 180 → **193**, test loss 10.69 → **10.67** = R **5.00** + 0.25 × L **22.67** (train **9.58**); slide 8, R 5.03 → **5.00**; slide 12, MSE do flow (EMA) **1.206** no teste e **1.189** no treino; slide 22, 2 × **5.00** / 784; slide 28, KL do CVAE **17.4** nats. As trocas foram feitas na imagem do slide, na mesma fonte (Inter), e na camada de texto do PDF. As métricas dos slides 13–19 e 27–30 vêm de uma análise feita fora do repositório, com o checkpoint anterior do CFG, e não foram recalculadas.
- **Observação:** os números dos slides vêm do juiz MLP nos latentes (98% com *w* = 3); a Seção 9.4 do notebook usa um CNN nas imagens (96,6%). Se a banca perguntar, os dois juízes são diferentes.
- **Próximos passos / pendências:** ensaiar com cronômetro (meta: 5 min por pessoa); enviar o e-mail até 30/11.

### 2026-11-28 — Guilherme
- **Tarefa:** `[notebook]` `[docs]` Ajustes depois da migração para safetensors
- **O que foi feito:**
  - Seção 0.1: `find_checkpoint` baixa o checkpoint de `notebooks/<nome>.safetensors` no GitHub quando ele não existe no disco. Sem isso, *Executar tudo* num Colab novo parava com `FileNotFoundError`, porque o Colab abre só o notebook, sem os arquivos do repositório, e agora `TRAIN_* = False` é o padrão. A varredura de β (`search_base=False`) não baixa nada.
  - Seção 9.4 e resumo (Seção 11): tabela do CFG atualizada com as saídas da rodada salva (juiz 90,3%; *w* = 1 → 87,1%; *w* = 3 → 96,6%).
  - `tools/cfg_cells.py` sincronizado com a Seção 9 do notebook (safetensors, `find_checkpoint`, números novos) e `tools/add_cfg_section.py` ajustado para os novos padrões da Seção 0. Rodar o script não muda mais nenhuma célula, só limpa as saídas da Seção 9.
  - `requirements.txt` com `safetensors`; `.gitignore` ignora `*.safetensors` gerados no treino, menos os de `notebooks/`.
  - README: como rodar (flags novas e download automático), tabela do CFG e estrutura do repositório.
- **Arquivos / links:** `notebooks/final_task_refactored.ipynb`, `tools/`, `requirements.txt`, `.gitignore`, `README.md`
- **Próximos passos / pendências:** conferir se os números dos slides batem com a tabela nova (as diferenças são de até 0,7 ponto); enviar o e-mail até 30/11.

### 2026-11-27 — João Paulo
- **Tarefa:** `[notebook]` Checkpoints em safetensors + modo "só carregar"
- **O que foi feito:**
  - Seção 0.1 nova com `save_model`, `load_model_file` e `find_checkpoint`. Os pesos são salvos em `.safetensors`, e config, época, métricas e histórico de loss vão nos metadados. Os `.pt` antigos ainda carregam. Cada checkpoint é procurado primeiro em `BASE_DIR` e depois na pasta do modelo.
  - Seção 0: `TRAIN_*` = `False` por padrão; `RUN_BETA_ANALYSIS = False` pula a Seção 5 (as figuras da rodada ficam embutidas no texto); `SAVE_FIGURES = False` não grava PNG.
  - Checkpoints finais em `notebooks/`: `vae.safetensors` (melhor época 193), `cvae.safetensors` (melhor época 190), `flow_model.safetensors` e `cfg_flow.safetensors`. Notebook salvo com todas as saídas.
  - Seção 8 com `seed=32`; título da Seção 10 virou "Try it yourself (CVAE)".
- **Arquivos / links:** `notebooks/final_task_refactored.ipynb`, `notebooks/*.safetensors`
- **Observação:** registrado por Guilherme a partir dos commits `304007e` e `3f4f956`.

### 2026-11-26 — Guilherme
- **Tarefa:** `[notebook]` `[docs]` Revisão final antes da entrega
- **O que foi feito:**
  - Seção 8: `generate_data_samples` ignorava a semente (criava um `torch.Generator` que nunca era usado), então `seed=2` não fixava a figura. Agora usa `torch.manual_seed(seed)`. O padrão passou a ser `seed=None`, assim o widget da Seção 10 continua gerando estilos diferentes a cada clique.
  - Seção 7.1: nota explicando que o notebook usa t = 0 no dado e t = 1 no ruído, o contrário do enunciado (mesma reta com t → 1 − t), e que a Seção 9 segue a convenção do enunciado.
  - Célula de título: o `#` sem espaço impedia o título de aparecer como cabeçalho. Também saiu o badge do Colab repetido (já existe na primeira célula).
  - Tabela "Em andamento" atualizada.
- **Arquivos / links:** `notebooks/final_task_refactored.ipynb`, `CHANGELOG.md`
- **Próximos passos / pendências:** rodar de novo as Seções 7.5 e 8 no Colab e salvar com as saídas (a figura da Seção 8 salva no notebook ainda é da execução sem semente); o `cfg_flow.pt` precisa vir da mesma rodada que o `vae.pt` usado (o de `results/cfg_flow/` casa com o VAE de 20 épocas de `results/base_vae/`); enviar o e-mail até 30/11.

### 2026-11-25 — Guilherme
- **Tarefa:** `[slides]` Rota B dos slides alinhada com a Seção 9 do notebook entregue
- **O que foi feito:** os slides da Rota B vinham de outro notebook (rede 4 × 512, 2,43 M parâmetros, 97,9% com outro juiz). Foram refeitos com as figuras e números da execução no Colab: arquitetura Φ(z, t, c) com adaLN (0,97 M, p_uncond = 0,15), flow incondicional (w = 0) × VAE sozinho, grade das 36 classes (96,6% com w = 3), varredura de w e comparação de samplers. Tabelas "Rota A × Rota B" e "decisões" atualizadas; slide final só com o link do notebook/repositório; imagem "UFMG 2026" gerada de novo com o código da Seção 9; linha do slide 3 corrigida. Os apêndices que dependiam do outro notebook (flow matching, retidão, samplers, CFG, juiz/LDA) saíram; o do ELBO ficou. Agora são 24 slides.
- **Arquivos / links:** `slides/Apresentacao_VAE_Rectified_Flow_EMNIST-36.pdf`

### 2026-11-25 — Guilherme
- **Tarefa:** `[notebook]` `[entrega]` *Executar tudo* no Colab (T4) + números finais
- **O que foi feito:** notebook executado inteiro no Colab com GPU T4 e salvo com as saídas (commit `4da71ab`), sem erros. Números do bônus atualizados no README, na tabela da Seção 9.4 e no resumo (Seção 11). Corrigido o gráfico de loss do Flow (Seção 7.5), que não aparecia: `plot_loss_history` usava `plt.show()`, que não faz nada depois do `matplotlib.use("Agg")` da Seção 3.2. Agora usa `display(fig)`, como as outras funções de plot.
- **Resultados:** classificador 90,4% no teste real; CFG com Heun 25 passos: *w* = 0 → 2,7%, *w* = 1 → 87,8%, *w* = 3 → **96,6%**, *w* = 5 → 97,6%. VAE: melhor época 180, teste R ≈ 5,0. CVAE: melhor época 191 (teste 9,24).
- **Próximos passos / pendências:** rodar de novo só as células da Seção 7.5 no Colab (ou *Executar tudo*) para o gráfico de loss do Flow aparecer; alinhar os números da Rota B nos slides; enviar o e-mail até 30/11.

### 2026-11-25 — Guilherme
- **Tarefa:** `[cfg]` `[notebook]` Pipeline incondicional explícito + reprodutibilidade da avaliação
- **O que foi feito:** nova célula na Seção 9.3 que mostra a Etapa 3 do enunciado isolada: Φ(z, t, ∅) (CFG com *w* = 0) + decoder do VAE, comparada com o VAE sozinho a partir do mesmo z(0). O classificador "juiz" da Seção 9.4 passou a ter semente fixa (antes os números variavam ~1 ponto por execução). A Seção 9 foi testada em CPU com os checkpoints de `results/` e roda sem erros.
- **Arquivos / links:** `tools/cfg_cells.py`, `notebooks/final_task_refactored.ipynb` (regenerado com `tools/add_cfg_section.py`), `README.md`
- **Próximos passos / pendências:** *Executar tudo* no Colab (T4) e salvar com as saídas; alinhar os números da Rota B nos slides com a Seção 9; enviar o e-mail até 30/11.

### 2026-11-25 — Guilherme
- **Tarefa:** `[cfg]` `[notebook]` Integração do CFG no notebook refatorado
- **O que foi feito:** o João substituiu `final_task.ipynb` por `final_task_refactored.ipynb`, o que gerou conflito com a seção de CFG. O conflito foi resolvido aceitando o notebook refatorado, e o bônus virou a **Seção 9**, nas convenções dele: `CFG_DIR` e `TRAIN_CFG_FLOW` na Seção 0 (treinar ou carregar), subseções 9.1–9.5 e tabela de resultados. "Try it yourself" passou a ser a Seção 10 e "Summary" a 11 (com o item 6 sobre CFG). Índice, overview e badge do Colab atualizados.
- **Arquivos / links:** `notebooks/final_task_refactored.ipynb`, `tools/cfg_cells.py`, `tools/add_cfg_section.py`
- **Resultados:** Seção 9 testada dentro do notebook refatorado, nos modos treinar e carregar.

### 2026-11-25 — João Paulo
- **Tarefa:** `[notebook]` Refatoração do notebook final
- **O que foi feito:** `notebooks/final_task_refactored.ipynb` substitui `final_task.ipynb`: seções numeradas com teoria e arquitetura, Seção 0 com Google Drive e chaves treinar/carregar, β sweep com 4 valores, discussão dos resultados e resumo final.
- **Observação:** registrado por Guilherme a partir dos commits `929ad6b` e `94b0a7a`.

### 2026-11-24 — Guilherme
- **Tarefa:** `[cfg]` `[notebook]` `[docs]` Bônus (CFG) + organização do repositório
- **O que foi feito:**
  - Nova seção **Bonus (+5)** no `notebooks/final_task.ipynb` (hoje Seção 9 do notebook refatorado), antes de *Try it yourself*: campo de velocidade condicional Φ(z, t, c) com blocos AdaLN, embedding de classe + token nulo, *label dropout* (p = 0,15), EMA dos pesos e amostragem Euler/Heun com **Classifier-Free Guidance**. Treinado sobre os latentes do **VAE incondicional**.
  - Avaliação quantitativa: um CNN classificador treinado no EMNIST real mede se o caractere gerado é da classe pedida (acurácia × *w*, Euler × Heun, diversidade).
  - Widget com controle deslizante para *w*. Célula de setup (cria as pastas) e badge do Colab no topo do notebook.
  - README reescrito (visão geral, resultados, como rodar, estrutura). O enunciado foi para `docs/enunciado.md` e o plano de ensino para `docs/plano_de_ensino.md`. O código antigo em scripts (`src/`, `train_vae.py`, notebook 01) foi para `legacy/`.
- **Arquivos / links:** `tools/cfg_cells.py` (fonte das células), `tools/add_cfg_section.py`, `results/cfg_flow/`
- **Resultados:** 100 épocas em CPU (~5 min). Acurácia de classe das amostras (CNN treinado no EMNIST real, que acerta 89,8% no teste real): *w* = 0 → 2,6% (acaso), *w* = 1 → 87,6%, *w* = 3 → **97,7%**, *w* = 5 → 98,6%. Heun com 5 passos já é suficiente. Figuras e métricas em `results/cfg_flow/`. As saídas do notebook ainda precisam ser geradas no Colab.
- **Próximos passos / pendências:** rodar *Executar tudo* no Colab com GPU e salvar o notebook com as saídas; slides; e-mail.

### 2026-11-23 — João Paulo
- **Tarefa:** `[notebook]` `[vae]` `[flow]` `[sampler]` Notebook final
- **O que foi feito:** `notebooks/final_task.ipynb` com dados, VAE, análise de β, **CVAE** (decoder condicionado na classe), **Rectified Flow** no latente (VelocityNet com embedding senoidal, samplers Euler e Heun), visualização do campo de velocidade em PCA, geração completa flow + CVAE e widget "Try it yourself".
- **Arquivos / links:** `notebooks/final_task.ipynb`
- **Resultados:** flow treinado por 200 épocas nos latentes do CVAE (MSE de validação ≈ 1,32).
- **Observação:** registrado por Guilherme a partir do commit `de9aafb`. João / Fábio, corrijam se a divisão foi outra.

### 2026-11-14 — Guilherme
- **Tarefa:** `[entrega]` Cadastro do grupo
- **O que foi feito:** grupo cadastrado na planilha oficial como **Grupo 4** (João Paulo Lara, Fábio, Guilherme Martins Dijan Domenico).
- **Próximos passos / pendências:** João Paulo e Fábio combinarem quem pega o Flow (Φ) e quem pega o CFG + notebook + slides.

### 2026-11-14 — Guilherme
- **Tarefa:** `[vae]` Treino real do VAE + entrega para o grupo
- **O que foi feito:** VAE treinado no EMNIST-36 real (20 épocas, CPU, ~21 min). Checkpoint, latentes, figuras e log salvos no repositório. Download do EMNIST com espelho de reserva.
- **Arquivos / links:** `results/base_vae/` (`vae.pt`, `latents.pt`, figuras, `metrics.json`, `train_log.txt`)
- **Resultados:** teste R(x) = 5,37, L(x) = 23,0, 16/16 dimensões ativas, μ_E com média ≈ 0 e desvio ≈ 0,97. Reconstruções nítidas; amostras de N(0, I) sem Flow ainda misturadas (baseline).
- **Próximos passos / pendências:** **m = 16 combinado.** Flow (Φ) pode começar direto de `results/base_vae/latents.pt`.

### 2026-11-14 — Guilherme
- **Tarefa:** `[dados]` `[vae]` Base do projeto: dataloader EMNIST-36 + VAE
- **O que foi feito:**
  - `src/dataset.py`: EMNIST `balanced` filtrado para 36 classes (86.400 treino / 14.400 teste), orientação corrigida, modo `fake` para testes.
  - `src/vae.py`: VAE convolucional (encoder com μ_E e log σ_E, decoder μ_D), loss R(x) + β·L(x) do enunciado (σ diagonal ou escalar), `save_vae`, `load_vae`, `encode_dataset`.
  - `src/vis_vae.py`: figuras de validação (reconstruções, amostras de N(0, I), interpolação, PCA, curvas).
  - `train_vae.py`: treino + escolha do melhor checkpoint + exportação de `vae.pt` e `latents.pt`.
  - `notebooks/01_base_dados_vae.ipynb`: versão Colab autossuficiente (gerada por `tools/build_notebook.py`).
- **Arquivos / links:** ver seção 6 do `README.md`.
- **Resultados:** código testado ponta a ponta com dados falsos (CPU). Treino real ainda não rodado (precisa baixar o EMNIST no Colab).
- **Próximos passos / pendências:** rodar o notebook no Colab com GPU, conferir as figuras, compartilhar `vae.pt` e `latents.pt` (Drive) com quem fará o Flow. Combinar m = 16 com o grupo.

### 2026-11-08 — Guilherme
- **Tarefa:** `[docs]` Organização inicial do repositório
- **O que foi feito:** README com o resumo técnico do enunciado, prazos e checklist; `Plano de Ensino.md`; `.gitignore`; criação deste CHANGELOG.
- **Arquivos / links:** `README.md`, `Plano de Ensino.md`, `CHANGELOG.md`
- **Próximos passos / pendências:** cadastrar o grupo na planilha e dividir as tarefas da tabela "Em andamento".
