# Semantic Text Similarity Search 🔍

**Semantic Text Similarity Search** é um sistema inteligente de busca semântica que utiliza processamento de linguagem natural (NLP) e similaridade vetorial para encontrar resultados baseados no *significado* e *contexto* da sua consulta, superando largamente as limitações da pesquisa tradicional focada apenas em palavras-chave exatas.

---

## 🎯 Objetivo e Descrição

O projeto foi projetado para operar sobre uma pipeline de ponta a ponta: coletar dados não estruturados da internet (artigos da Wikipédia, por exemplo), processá-los de modo otimizado via chunking inteligente, e então convertê-los em representações matemáticas densas (embeddings) geradas por redes neurais state-of-the-art. 

Isso permite criar um banco indexado de conhecimento. Quando uma pergunta complexa é feita ao sistema, a infraestrutura avalia distorções de similaridade para trazer quase de maneira instantânea as respostas mais assertivas e contextuais ao vocabulário, seja em pesquisas analíticas ou em contextos acadêmicos corporativos.

---

## ✨ Funcionalidades Principais

- 🕷️ **Web Scraping**: Coleta paralela e higienização refinada de artigos e documentações gigantes da web.
- 🧩 **Smart Text Chunking**: Segmentação avançada em nível de sentenças preservando os limites lógicos e aplicando *overlapping* (sobreposição) para não perder desfechos temáticos durante as quebras de bloco.
- 🧠 **Embeddings Neurais Contextuais**: Utiliza Sentence Transformers (com o modelo `all-MiniLM-L6-v2`) para a extração do mapeamento de alta dimensão (384-D) do idioma inglês e de sintaxes técnicas.
- ⚡ **Busca Vetorial FAISS**: Aderência estrita à topologia do FAISS para escalabilidade massiva das distâncias L2 e Cossenos.
- 💻 **CLI / Terminal Interativo**: Disponibiliza um testador de pipeline via terminal para consultas iterativas a frio.

---

## 🚀 Instalação e Execução Local

### Pré-requisitos
- Python 3.9+
- `pip` (Gerenciador de pacotes)

### Passo a Passo

1. **Clone o seu repositório:**
   ```bash
   git clone https://github.com/SeuUsuario/Semantic-Text-Similarity-Search.git
   cd Semantic-Text-Similarity-Search
   ```

2. **Crie e ative um ambiente virtual:**
   ```bash
   python -m venv venv
   
   # No Windows (PowerShell/CMD):
   venv\Scripts\activate
   # No Linux/MacOS:
   source venv/bin/activate
   ```

3. **Instale as dependências nativas (após ter ativado o venv):**
   ```bash
   pip install -r requirements.txt
   ```

*(Nota: Alguns pacotes paralelos ao Faiss ou NLTK podem extrair seus próprios corpora após iniciação caso não se encontrem em cache).*

---

## 📖 Como Usar

Com as dependências estáticas devidamente processadas e instaladas, para iterar ou validar as respostas da predição, a principal porta de entrada do software interativo está localizada no diretório raiz:

```bash
python test_search.py
```

Esta funcionalidade validará os arquivos estáticos na pasta `data/index/` e `data/processed/`, instanciará os modelos de embeddings pela API do PyTorch na memória e, em seguida, habilitará para você um prompt em repetição livre, bastando digitar seus alvos semânticos.

---

## 🔍 Exemplo Real de Busca

Um exemplo prático do Testador CLI com foco nos conceitos gerados pelos artigos processados.

**Input da busca:**
```text
Digite sua busca: machine learning backpropagation values
```

**Output simplificado devolvido:**
```text
Encontrados 5 resultados:
------------------------------------------------------------
🏆 Rank: 1 | 📊 Score: 0.1696
📌 Título: Machine learning - Wikipedia
🔗 URL: https://en.wikipedia.org/wiki/Machine_learning
🧩 Chunk: en_wikipedia_org_wiki_Machine_learning_0072_30e3a3e4 (Índice Original: 72)

📝 Trecho do Texto:
The backpropagated value (secondary reinforcement) is the emotion toward the consequence situation. The CAA exists in two environments...
------------------------------------------------------------
```
*(O modelo ignorou dezenas de falsos positivos léxicos e focou-se perfeitamente no subtexto em backpropagation e reinforcement de fato).*

---

## 🛠️ Arquitetura e Tecnologias

- **Linguagem Core**: `Python`
- **NLP / Embeddings**: `sentence-transformers` & `Hugging Face`
- **Algoritmo de Distanciamento Vetorial**: `faiss-cpu` (Meta/Facebook AI)
- **Extração Web Crawling**: `requests` & `beautifulsoup4`
- **Manipulação de Tensores**: `numpy`
- **Tokenizer Padrão**: `nltk` (Módulo Punkt Sentence Tokenizer)

---

## 🤝 Contribuição

Todo e qualquer aprimoramento nesta base (por exemplo: criação de end-points FastAPI ou a implementação do suporte RAG por uma LLM paralela) de comunidade é muito bem-vinda:

1. Efetue um **Fork** base do projeto.
2. Inicie sua recém-criada **Branch** (`git checkout -b feature/MinhaFeatureIncrivel`).
3. Commit suas grandes (ou pequenas) alterações (`git commit -m 'feat: Implementada MinhaFeatureIncrivel'`).
4. Empurre rumo à nuvem (`git push origin feature/MinhaFeatureIncrivel`).
5. Faça acontecer um **Pull Request**.

---

## 📄 Licença

Este projeto é desenvolvido e lançado sob a [MIT License](LICENSE) (Sinta-se inteiramente livre para criar, utilizar de forma privativa e distribuir para terceiros respeitando os sub-direcionais base de Copyright).
