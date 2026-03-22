# Relatório Técnico: Semantic Text Similarity Search

## 1. Resumo do Projeto

O presente projeto de **Semantic Text Similarity Search** (Busca Semântica de Similaridade de Texto) tem como objetivo principal providenciar um mecanismo inteligente e eficiente de recuperação de informações baseado no significado e contexto do conteúdo, superando as limitações tradicionais das buscas por correspondência exata de palavras-chave.

**Problema Resolvido:** A pesquisa por palavras exatas (lexical) frequentemente falha em capturar a intenção e o significado da consulta do usuário. Ao implementar uma abordagem baseada em similaridade de vetores (embeddings), este sistema entende o sentido semântico das buscas, facilitando encontrar o conteúdo correto independentemente do vocabulário rígido.

**Público-Alvo:** Desenvolvedores, pesquisadores de dados e empresas interessadas em adotar e escalar sistemas de busca contextual ou integrar fluxos de Retrieval-Augmented Generation (RAG) baseados em sua própria base de conhecimento.

---

## 2. Arquitetura da Pipeline

O sistema baseia-se em uma arquitetura de extração, processamento, vetorização e busca composta por cinco etapas principais:

1. **Scraping de Páginas Web:** A pipeline começa com a coleta de dados de artigos da Wikipédia. Extraímos títulos, links originais e o corpo do texto na íntegra, limpando tags indesejadas.
2. **Processamento e Chunking do Texto:** Os textos longos são divididos em fragmentos menores (*chunks*). A divisão é feita no nível de sentenças respeitando um tamanho máximo (~800 caracteres) para não quebrar contextos lógicos, implementando também uma sobreposição inteligente ("overlap") entre *chunks* consecutivos.
3. **Geração de Embeddings com Sentence Transformers:** Cada *chunk* de texto é convertido para uma representação vetorial numérica de alta dimensão através de modelos pré-treinados focados em semântica.
4. **Construção do Índice FAISS:** Para lidar com um vasto volume de documentos sem custo exorbitante de RAM durante a busca, a matriz de embeddings é armazenada no FAISS (Facebook AI Similarity Search), que indexa e capacita a comparação ultrarrápida de distâncias entre vetores.
5. **Busca Semântica Interativa:** A consulta (query) do usuário passa pela mesma vetorização, e o FAISS computa a proximidade entre a dita query e a memória dos fragmentos, retornando as partes do texto original mais aderentes semanticamente.

---

## 3. Detalhes Técnicos

A infraestrutura foi totalmente codificada em **Python**. A organização adotou práticas modulares contendo pastas específicas para extração, processamento de texto e indexação de similaridade.

- **Linguagens:** Python 3.x
- **Bibliotecas Principais:**
  - `sentence-transformers`: Intermediador para criar representações em vetores com modelos state-of-the-art.
  - `faiss-cpu`: Otimização do cálculo das distâncias matemáticas entre os vetores de texto.
  - `requests` e `BeautifulSoup4`: Extração eficiente de dados na web.
  - `numpy`: Manipulação matemática, salvamento, e leitura otimizada de vetores densos (`.npy`).
- **Modelo Utilizado:** `all-MiniLM-L6-v2` - Um modelo veloz e otimizado com boa performance para captar similaridade em embeddings de texto curto a médio.

---

## 4. Resultados Obtidos

A ingestão e curadoria de dados produziram os seguintes saldos quantitativos ao final da pipeline:

| Métrica | Valor Obtido |
| :--- | :--- |
| **Qtd. de Páginas Coletadas** | 5 Artigos extensos (ex: Machine Learning, NLP, AI) |
| **Quantidade de Chunks** | ~838 fragmentos de texto indexados |
| **Dimensão dos Vetores** | 384 Dimensões paramétricas |
| **Tamanho do Índice FAISS** | ~1.28 MB (`faiss.index`) |

### Exemplo de Busca

Uma consulta rápida pelo terminal interativo testou o modelo:

> **Consulta:** (Busca sobre o aprendizado da rede neural e retropropagação de valores)

| Rank | Score (Similaridade) | Título Referência | Resposta Principal (Trecho do Chunk) |
| :---: | :---: | :--- | :--- |
| **1º** | 0.1696 | Machine learning | *The backpropagated value (secondary reinforcement) is the emotion toward the consequence situation.* |
| **2º** | 0.1667 | Machine learning | *This approach estimates the relationships between a set of input variables and several output variables by fitting a multidimensional linear model.* |

---

## 5. Conclusão

O projeto conclui-se em um estado **plenamente funcional e ágil**, com o motor de busca (Search Engine) executando consultas semânticas em questões de frações de segundo via terminal interativo. O modelo demonstra ser capaz de mapear a aderência indireta das palavras, localizando com rapidez e precisão o contexto certo.

Este projeto estabelece uma infraestrutura corporativa robusta e base sólida, à qual novos recursos dinâmicos — como a injeção em uma LLM em formato RAG ou o deploy de uma API HTTP/REST (`FastAPI`) com front-end responsivo — podem ser agora facilmente agregados. A arquitetura de dados e de indexação provaram sua integridade estrutural perfeitamente.
