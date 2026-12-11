# Reasoning, RAG e Multi-Agente com IA — do agente único ao deploy

🧩 **Projeto 1** do curso **Construção e Deploy de Agentes de IA**: *Reasoning, RAG e Multi-Agente Setup (ReAct Agents)*. O projeto testa como **raciocínio (Reasoning)**, **recuperação de informação (RAG)** e **times de agentes (Multi-Agente)** melhoram as respostas de um LLM em tarefas complexas. O caso de estudo é a **Nvidia (NVDA)**: existe relação entre os fatos jurídicos da empresa e os seus dados financeiros?

- **Os cinco setups** — cada script de `01` a `05` testa uma forma diferente de montar os agentes: um agente de pesquisa, um agente financeiro, um time com os dois, o time com **raciocínio** e o time com raciocínio **e uma base de conhecimento própria (RAG)**
- **O deploy** — o melhor setup (o `05`, que junta tudo) vira uma **web app em Streamlit** (`06`), em que qualquer pessoa faz a pergunta pelo navegador
- **A tecnologia** — agentes montados com **phidata**, o LLM **GPT-4o** da OpenAI, **DuckDuckGo** para notícias, **Yahoo Finance** para dados de mercado e **LanceDB** como banco vetorial do relatório anual da Nvidia

> ### ⭐ O resultado
> Na web app (06), o usuário escreve a pergunta, clica em **Executar Análise** e recebe a resposta do time de agentes — que pesquisou na web, consultou os dados financeiros, buscou trechos do relatório anual da Nvidia e raciocinou sobre tudo isso antes de responder. → [06 — Deploy com Streamlit](#06--deploy-a-web-app-em-streamlit)

Este README explica **o que cada script faz e o que ele acrescenta ao anterior**, para um leigo acompanhar o aprofundamento do projeto.

---

## Visão geral

![Arquitetura do projeto Reasoning, RAG e Multi-Agente](arquitetura-linkedin.svg)

**Como ler o desenho, em linguagem simples** (os números seguem os fluxos do diagrama):

1. **Indexação (script 05):** o relatório anual da Nvidia (PDF) é baixado, dividido em trechos e transformado em *embeddings* (números que representam o sentido do texto), guardados no **LanceDB**, na pasta `rag/lancedb`.
2. O **usuário** envia a tarefa ao **Agente Coordenador** — no terminal (scripts 01 a 05) ou na página web (script 06).
3. O Coordenador **raciocina e delega**: o **Agente Financeiro** consulta o **Yahoo Finance** e o **Agente de Pesquisa** busca notícias no **DuckDuckGo**.
4. O Coordenador busca no **LanceDB** os trechos do relatório mais parecidos com a pergunta — é o **RAG**.
5. Todos os agentes "pensam" com o **GPT-4o**, pela **OpenAI API**; os embeddings usam o modelo `text-embedding-3-small`. A chave fica no arquivo `.env`, fora do código.
6. O Coordenador cruza as fontes e devolve **uma resposta única** ao usuário.

> A imagem também está em [`arquitetura-linkedin.png`](arquitetura-linkedin.png), em alta resolução.

---

## A evolução do código, em seis scripts

Cada script **reaproveita o anterior e acrescenta uma camada**. A pergunta fica sempre em torno da Nvidia, para dar para comparar: o que muda é **quantos agentes trabalham**, **se eles raciocinam** e **de onde vem o conhecimento**.

| # | Arquivo | Agentes | Raciocínio | Conhecimento próprio (RAG) | O que acrescenta |
|---|---|---|---|---|---|
| **01** | [`01_dsa_agente_pesquisa.py`](01_dsa_agente_pesquisa.py) | 1 (Pesquisa) | — | — | Um agente com uma ferramenta: busca na web |
| **02** | [`02_dsa_agente_financeiro.py`](02_dsa_agente_financeiro.py) | 1 (Financeiro) | — | — | Outro agente, outra ferramenta: dados de mercado |
| **03** | [`03_dsa_multi-agente.py`](03_dsa_multi-agente.py) | 2 + Coordenador | — | — | Um **time**: o coordenador divide a tarefa |
| **04** | [`04_dsa_agente_com_raciocinio.py`](04_dsa_agente_com_raciocinio.py) | 2 + Coordenador | ✅ | — | O time **raciocina** antes de responder |
| **05** | [`05_dsa_agente_com_rag.py`](05_dsa_agente_com_rag.py) | 2 + Coordenador | ✅ | ✅ | O time consulta o **relatório anual** da Nvidia |
| **06** | [`06_dsa_agente_com_rag_deploy.py`](06_dsa_agente_com_rag_deploy.py) | 2 + Coordenador | ✅ | ✅ | O setup 05 vira uma **web app** |

Os scripts **01 a 05 são os cinco setups** testados; o **06 é o deploy** do melhor deles.

---

### 01 — Um agente que pesquisa na web

**O que faz.** Cria o **Agente de Pesquisa** e pergunta: *"Quais os fatos jurídicos recentes ligados à Nvidia?"* A resposta aparece no terminal, aos poucos, junto com as buscas que o agente fez.

**Conceito.**
- **Agente de IA** é um LLM que, além de escrever, **decide usar ferramentas** para buscar o que não sabe. *Analogia:* um estagiário que, em vez de responder de memória, vai até o Google antes.
- **ReAct** (*Reason + Act*) é esse ciclo: o agente pensa no que precisa, age (chama a ferramenta), lê o resultado e então responde.

**Como o código faz.**
- `load_dotenv()` carrega a chave da OpenAI do arquivo `.env`.
- `Agent(name="Agente de Pesquisa", role="Pesquisar na Web", model=OpenAIChat(id="gpt-4o"), tools=[DuckDuckGo()])`.
- `instructions=["Gere a resposta no idioma Português do Brasil"]`, `markdown=True` e `show_tool_calls=True`, para mostrar cada busca.
- `print_response(..., stream=True)` exibe a resposta enquanto ela é gerada. Erros na criação do agente ou na consulta são capturados e explicados, sem quebrar o programa.

**Por que assim.** É a peça mínima: um agente, uma ferramenta, uma pergunta. Prova que o agente consegue buscar informação atual — algo que o LLM sozinho, treinado com dados antigos, não tem.

---

### 02 — Um agente especialista em dados financeiros

**O que acrescenta.** Troca a busca na web por uma ferramenta de **dados de mercado**. O **Agente Financeiro** responde: *"Compartilhe recomendações de analistas para NVDA."*

**Conceito.** Cada agente é **especialista** no que a sua ferramenta permite fazer. *Analogia:* o repórter sabe buscar notícias; o analista sabe ler balanços. São papéis diferentes.

**Como o código faz.**
- `tools=[YFinanceTools(stock_price=True, analyst_recommendations=True, company_info=True, company_news=True)]`: cotação, recomendações de analistas, informações e notícias da empresa, via Yahoo Finance.
- Nova instrução: `"Sempre use tabelas para exibir dados"` — as instruções dizem **como** o agente responde, não **o que** ele faz.

**Por que assim.** Antes de juntar os dois agentes, cada um é testado sozinho. Assim, se o time falhar depois, já se sabe que cada peça funciona.

---

### 03 — Multi-Agente: um time com coordenador

**O que acrescenta.** Os dois agentes passam a trabalhar **juntos**. Um terceiro agente, o **Coordenador**, recebe uma tarefa com duas partes — *"Pesquise na web sobre fatos jurídicos relacionados à NVDA e compartilhe recomendações de analistas"* — e distribui cada parte para quem sabe fazer.

**Conceito.** Num **sistema multi-agente**, um agente líder lê a tarefa, quebra em subtarefas e escolhe o membro certo pelo `name` e pelo `role` de cada um. Depois junta as respostas. *Analogia:* um editor que pede as notícias ao repórter, os números ao analista e escreve a matéria final.

**Como o código faz.**
- Os dois agentes dos scripts 01 e 02 são criados como antes.
- `Agent(team=[agente_pesquisa_dsa, agente_financeiro_dsa])` cria o Coordenador. Ele não tem ferramentas próprias: a ferramenta dele é o time.

**Por que assim.** Uma pergunta real quase nunca cabe numa ferramenta só. O time resolve as duas partes numa única chamada. **A limitação:** o Coordenador **junta** as respostas, mas não as **cruza** — o bloco jurídico e o bloco financeiro aparecem lado a lado, sem relação entre eles.

---

### 04 — Reasoning: o time pensa antes de responder

**O que acrescenta.** O mesmo time, agora com **raciocínio ligado**. A pergunta muda e exige cruzar as fontes: *"Existe relação entre os elementos jurídicos e os dados financeiros da Nvidia?"*

**Conceito.**
- **Reasoning** é dar ao modelo a capacidade de **usar a própria saída para checar se ela faz sentido** antes de seguir. Cada passo alimenta o próximo — é a **cadeia de pensamento** (*Chain of Thought*, CoT).
- *Analogia:* em vez de entregar o primeiro rascunho, o editor relê, confere se as notícias explicam os números e só então fecha a matéria.

**Como o código faz.**
- No Coordenador: `reasoning=True` (habilita o raciocínio) e `structured_outputs=True` (cada passo segue um formato estruturado).
- `print_response(tarefa, stream=True, show_full_reasoning=True)` mostra **as etapas do raciocínio** no terminal, não só a resposta final.
- `console.rule("Reasoning Agent")` desenha um título no terminal para separar a saída.

**Por que assim.** No script 03 o modelo recebia os dois blocos de dados mas não fazia ideia da relação entre eles. Com o raciocínio, ele planeja, coleta e **relaciona** as informações. O preço é mais tempo e mais chamadas ao LLM.

---

### 05 — RAG: o time consulta o relatório anual da Nvidia

**O que acrescenta.** O time ganha uma **base de conhecimento própria**: o **relatório anual 2024 da Nvidia** (PDF), guardado num banco vetorial. Agora a resposta pode citar o que a própria empresa declarou, e não só o que está nas notícias.

**Conceito.**
- **RAG** (*Retrieval-Augmented Generation*) é **buscar trechos relevantes num documento e entregá-los ao LLM junto com a pergunta**. *Analogia:* uma prova com consulta — o aluno não decora o livro, mas sabe achar a página certa.
- **Embedding** é transformar um texto numa lista de números que representa o seu sentido. Textos parecidos viram números parecidos.
- **Banco vetorial** (aqui, o **LanceDB**) guarda esses números e encontra rapidamente os trechos mais parecidos com a pergunta.

**Como o código faz.**
- `PDFUrlKnowledgeBase(urls=[...NVIDIA-2024-Annual-Report.pdf])` baixa o PDF e o divide em trechos.
- `LanceDb(table_name="dsavectordb", uri="rag/lancedb", search_type=SearchType.vector, embedder=OpenAIEmbedder(model="text-embedding-3-small"))` define onde e como os trechos são guardados.
- `banco_vetorial.load(upsert=True)` gera os embeddings e grava no banco (*upsert* = atualiza se já existir, insere se não). É a etapa mais demorada; pode ser comentada depois da primeira execução.
- No Coordenador: `knowledge=banco_vetorial`. **Só o Coordenador acessa o banco** — os membros do time continuam com as suas ferramentas.
- A tarefa pede explicitamente: *"Verifique o relatório financeiro no banco de dados"*.

**Por que assim.** É o setup mais completo dos cinco: **time + raciocínio + conhecimento próprio**. Notícias e cotações dizem o que está acontecendo; o relatório anual diz o que a empresa reconhece como risco jurídico e financeiro. Por isso foi o escolhido para o deploy.

> No fim do script há uma nota didática sobre a diferença entre **instrução** (regra fixa de *como* responder, no `instructions`) e **tarefa** (a pergunta, que muda a cada execução e vai no `print_response` ou no `run`).

---

### 06 — Deploy: a web app em Streamlit

**O que acrescenta.** O setup 05 sai do terminal e vira uma **página web** (`streamlit run 06_dsa_agente_com_rag_deploy.py`). O usuário:
- **escreve a própria pergunta** numa caixa de texto (já vem preenchida com a pergunta sobre a Nvidia);
- clica em **Executar Análise** e espera enquanto os agentes trabalham;
- lê a **resposta dos agentes** formatada na própria página.

📸 **A web app em funcionamento** — a pergunta sobre a relação entre os elementos jurídicos e os dados financeiros da Nvidia e a resposta do time, organizada em litígios, regulamentação, propriedade intelectual e contratos:

![Web app Reasoning RAG Multi-Agent em Streamlit](imagens/app_web.png)

**Conceito.**
- **Deploy** é colocar a solução nas mãos de quem vai usar, sem precisar abrir o código nem o terminal.
- **Streamlit** transforma um script Python numa página web, sem escrever HTML nem JavaScript.

**Como o código faz.**
- O time de agentes é o mesmo do script 05, com `show_tool_calls=False` nos membros para a página ficar limpa.
- **Não reindexa o PDF:** usa `urls=[]` e **abre a tabela que o script 05 já criou** em `rag/lancedb`. Uma linha ajusta o phidata 2.5.5, que por padrão recriaria (e apagaria) a tabela a cada execução: `LanceDb._init_table = lambda self: self.connection.open_table(self.table_name)`.
- `multi_agente_com_raciocinio_rag.run(tarefa)` guarda a resposta numa variável (em vez de só imprimir); o texto é extraído com `get_content_as_string()` — ou `content`, se o primeiro não existir — e exibido com `st.write`.
- `st.spinner` mostra a mensagem de espera; qualquer falha vira um aviso com `st.error`, não uma página quebrada.

**Por que assim.** É o fechamento do projeto: os cinco setups mostraram qual arquitetura responde melhor, e o deploy permite **interagir diretamente com a solução**, automatizando a análise com agentes de IA.

---

## Como rodar

```bash
conda create --name dsap1 python=3.12
conda activate dsap1
conda install pip
pip install -r requirements.txt

python 01_dsa_agente_pesquisa.py           # 01: agente de pesquisa
python 02_dsa_agente_financeiro.py         # 02: agente financeiro
python 03_dsa_multi-agente.py              # 03: time de agentes
python 04_dsa_agente_com_raciocinio.py     # 04: time com raciocínio
python 05_dsa_agente_com_rag.py            # 05: time com raciocínio + RAG (cria o banco vetorial)
streamlit run 06_dsa_agente_com_rag_deploy.py   # 06: web app no navegador (localhost:8501)
```

> **A chave da OpenAI não está no repositório.** Crie um arquivo `.env` na pasta do projeto com `OPENAI_API_KEY=<SUA_CHAVE>`.

> **Ordem importa para o 06:** a web app abre o banco vetorial em `rag/lancedb`, criado pelo script 05. Se a pasta não existir, rode o 05 antes.

---

## Ajustes de compatibilidade

| Ponto | O que acontece | Como foi resolvido |
|---|---|---|
| **Busca no DuckDuckGo** | O phidata importa o pacote antigo `duckduckgo_search`, descontinuado e renomeado para `ddgs` (as versões antigas falham com "202 Ratelimit") | O arquivo local [`duckduckgo_search.py`](duckduckgo_search.py) "traduz" as chamadas antigas para o `ddgs` |
| **Yahoo Finance** | Versões antigas do `yfinance` são bloqueadas pelo Yahoo | `yfinance 1.7.0` no [`requirements.txt`](requirements.txt) |
| **LanceDB no deploy** | No phidata 2.5.5, criar o `LanceDb()` recria a tabela e apaga os dados já indexados | O script 06 troca `_init_table` para só **abrir** a tabela existente |
| **phidata × Agno** | O phidata (`from phi...`) é o nome antigo do framework **Agno** (`from agno...`) | O projeto segue no phidata, como na aula; veja abaixo |

### Sobre o framework: phidata → Agno

O projeto passou por uma mudança de nome:
- **Phidata (Phi):** nome anterior do framework.
- **Agno:** nome atual do framework.

Por isso, você encontra exemplos de código utilizando `from phi...` em tutoriais mais antigos e `from agno...` na documentação atual. No Agno, os imports ficam assim:

| phidata (este projeto) | Agno (atual) |
|---|---|
| `from phi.agent import Agent` | `from agno.agent import Agent` |
| `from phi.model.openai import OpenAIChat` | `from agno.models.openai import OpenAIChat` |
| `from phi.tools.duckduckgo import DuckDuckGo` | `from agno.tools.duckduckgo import DuckDuckGoTools` |
| `from phi.tools.yfinance import YFinanceTools` | `from agno.tools.yfinance import YFinanceTools` |
| `from phi.vectordb.lancedb import LanceDb` | `from agno.vectordb.lancedb import LanceDb` |

Observe que alguns nomes de classes também mudaram, como `DuckDuckGo` para `DuckDuckGoTools`.

---

## Arquivos do projeto

| Arquivo | Conteúdo |
|---|---|
| [`01_dsa_agente_pesquisa.py`](01_dsa_agente_pesquisa.py) | Setup 1 — agente de pesquisa na web (DuckDuckGo) |
| [`02_dsa_agente_financeiro.py`](02_dsa_agente_financeiro.py) | Setup 2 — agente financeiro (Yahoo Finance) |
| [`03_dsa_multi-agente.py`](03_dsa_multi-agente.py) | Setup 3 — time de agentes com coordenador |
| [`04_dsa_agente_com_raciocinio.py`](04_dsa_agente_com_raciocinio.py) | Setup 4 — time com raciocínio (Reasoning) |
| [`05_dsa_agente_com_rag.py`](05_dsa_agente_com_rag.py) | Setup 5 — time com raciocínio e RAG; cria o banco vetorial |
| [`06_dsa_agente_com_rag_deploy.py`](06_dsa_agente_com_rag_deploy.py) | Deploy — web app em Streamlit com o setup 5 |
| [`rag/lancedb/`](rag/lancedb) | Banco vetorial com o relatório anual da Nvidia já indexado |
| [`duckduckgo_search.py`](duckduckgo_search.py) | Camada de compatibilidade entre o phidata e o `ddgs` |
| [`requirements.txt`](requirements.txt) | Bibliotecas com versão fixa |
| [`LEIAME.txt`](LEIAME.txt) | Roteiro original de execução |
| [`arquitetura-linkedin.svg`](arquitetura-linkedin.svg) · [`.png`](arquitetura-linkedin.png) | O desenho da arquitetura |
| [`imagens/`](imagens) | Print da web app em funcionamento |

---

## Glossário

| Termo | Em uma linha |
|---|---|
| **Agente de IA** | Programa que usa um LLM para decidir e agir, chamando ferramentas (busca, dados financeiros). |
| **Agente Coordenador** | O agente que lidera o time: divide a tarefa, delega e junta as respostas. |
| **Banco vetorial** | Banco de dados que guarda embeddings e acha os textos mais parecidos com uma pergunta. |
| **Chain of Thought (CoT)** | Cadeia de pensamento: o modelo resolve em etapas, usando cada saída para checar a próxima. |
| **Chave de API** | Senha que um programa usa para acessar um serviço (aqui, a OpenAI). |
| **Deploy** | Colocar a solução no ar para outras pessoas usarem. |
| **DuckDuckGo / ddgs** | Buscador usado pelo Agente de Pesquisa; `ddgs` é a biblioteca Python que o consulta. |
| **Embedding** | Lista de números que representa o sentido de um texto. |
| **`.env`** | Arquivo com segredos (a chave da OpenAI), fora do código. |
| **GPT-4o** | O LLM da OpenAI usado por todos os agentes. |
| **LanceDB** | O banco vetorial do projeto, gravado na pasta `rag/lancedb`. |
| **LLM** | Modelo de linguagem: o "cérebro" que escreve as respostas dos agentes. |
| **Multi-Agente** | Vários agentes com papéis diferentes trabalhando juntos numa tarefa. |
| **phidata (Agno)** | Biblioteca Python usada para montar os agentes e o time; Agno é o nome atual. |
| **RAG** | Buscar trechos relevantes de um documento e entregá-los ao LLM junto com a pergunta. |
| **ReAct** | *Reason + Act*: o agente alterna entre pensar e agir (usar ferramentas) até responder. |
| **Reasoning** | Raciocínio: o modelo planeja e confere as próprias etapas antes da resposta final. |
| **Streamlit** | Biblioteca que transforma um script Python numa página web. |
| **Ticker** | O código de uma ação na bolsa (ex.: `NVDA`, Nvidia). |
| **Upsert** | Atualiza o registro se ele já existe; insere se não existe. |
| **yfinance** | Biblioteca que busca cotações e dados de empresas no Yahoo Finance. |
