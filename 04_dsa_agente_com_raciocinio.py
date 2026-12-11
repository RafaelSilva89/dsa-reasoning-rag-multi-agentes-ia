# Projeto 1 - Reasoning, RAG e Multi-Agente Setup (ReAct Agents)

"""
Quando foi executado o script 03, nós buscamos dois blocos de dados:

- Um bloco de noticias sobre jurídicos relacionados a NVDA
- Outro bloco sobre cotação da NVDA e também sobre recomendações de analistas

O nosso modelo usou isso como entrada para então prever as palavras na saída, mas ele não faz ideia 
de relação entre esses dados, ele não cruza as informações, mas a proposta agora é fazer algo um pouco diferente, 
vamos fornecer para o Multi-Agente a capacidade de se retroalimentar, então vai usar a própria saída para checar 
se aquilo está coerente ou não, para então gerar a próxima saída, isso é o encadeamento das saídas de cada 
agente de IA e isso é o que chamamos de "cadeia de pensamento" (COT). Esse é o conceito de forma simples 
o conceito de "Reasoning".
"""

# Imports
import os
from phi.agent import Agent
from phi.model.openai import OpenAIChat
from phi.cli.console import console
from phi.tools.duckduckgo import DuckDuckGo
from phi.tools.yfinance import YFinanceTools
from dotenv import load_dotenv

# Carrega variáveis de ambiente do arquivo .env
load_dotenv()

try:
    # Criação do Agente Jurídico para pesquisas na web
    agente_pesquisa_dsa = Agent(
        name = "Agente de Pesquisa",
        role = "Pesquisar na Web",
        model = OpenAIChat(id = "gpt-4o"),
        tools = [DuckDuckGo()],
        instructions = ["Gere a resposta no idioma Português do Brasil"],
        markdown = True,
        show_tool_calls = True
    )

    # Criação do Agente Financeiro para coleta de dados financeiros
    agente_financeiro_dsa = Agent(
        name = "Agente Financeiro",
        role = "Coletar Dados de Ativos Financeiros",
        model = OpenAIChat(id="gpt-4o"),
        tools = [YFinanceTools(
            stock_price = True,
            analyst_recommendations = True,
            company_info = True,
            company_news = True
        )],
        instructions = ["Sempre use tabelas para exibir dados", "Gere a resposta no idioma Português do Brasil"],
        markdown = True,
        show_tool_calls = True
    )

    # Criação do time de agentes (Multi-Agent)
    multi_agente_com_raciocinio = Agent(
        team = [agente_pesquisa_dsa, agente_financeiro_dsa],
        show_tool_calls = True,
        reasoning = True, # Habilita o raciocínio entre os agentes
        markdown = True,
        structured_outputs = True
    )

    # Define uma tarefa para o Time de Agentes
    """
    Na prática, a tarefa faz o papel da mensagem que você digitaria num chat: ela vai para o "gerente" do time, 
    e ele organiza o trabalho dos outros dois agentes.
    """
    tarefa = "Existe relacao entre os elementos juridicos e os dados financeiros da Nvidia?"

    # Define o formato para imprimir as regras no console (terminal ou prompt de comando)
    console.rule("[bold yellow]Reasoning Agent[/bold yellow]")

    # Executa a tarefa e imprime o resultado
    try:
        multi_agente_com_raciocinio.print_response(
            tarefa,
            stream = True, # mostra a resposta aos poucos, enquanto ela é gerada.
            show_full_reasoning = True # mostra as etapas de raciocínio.
        )
    except Exception as e:
        print(f"Erro ao executar a tarefa: {e}")

except Exception as e:
    print(f"Erro ao inicializar os agentes: {e}")


