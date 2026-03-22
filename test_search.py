import sys
import logging
from pathlib import Path

# Adiciona o diretório atual ao sys.path para imports funcionarem corretamente
sys.path.append(str(Path(__file__).parent))

from src.search.search_engine import SearchEngine

def main():
    print("🚀 Iniciando o Motor de Busca (isso pode levar alguns segundos)...")
    try:
        # Inicializa o SearchEngine (carrega modelo, index FAISS e chunks)
        engine = SearchEngine()
        print("✅ Motor de busca inicializado com sucesso!")
    except Exception as e:
        print(f"❌ Erro ao inicializar o motor de busca: {e}")
        print("Verifique se os chunks (chunks.json) e o índice (faiss.index) foram gerados corretamente.")
        return

    print("\n" + "="*60)
    print("🔍 TESTE INTERATIVO DE BUSCA SEMÂNTICA 🔍")
    print("Digite 'sair', 'exit' ou 'quit' para encerrar.")
    print("="*60 + "\n")
    
    while True:
        try:
            query = input("Digite sua busca: ").strip()
            if not query:
                continue
            
            if query.lower() in ['sair', 'exit', 'quit']:
                print("Encerrando o teste. Até logo!")
                break
            
            print(f"\nBuscando por: '{query}'...")
            
            # Realiza a busca, trazendo os 5 melhores resultados
            results = engine.search(query=query, top_k=5)
            
            if not results:
                print("Nenhum resultado encontrado. O índice pode estar vazio.\n")
                continue
            
            print(f"Encontrados {len(results)} resultados:")
            for result in results:
                print("-" * 60)
                print(f"🏆 Rank: {result.get('rank')} | 📊 Score: {result.get('similarity_score')}")
                print(f"📌 Título: {result.get('title', 'N/A')}")
                print(f"🔗 URL: {result.get('source_url', 'N/A')}")
                print(f"🧩 Chunk: {result.get('chunk_id')} (Índice Original: {result.get('chunk_index')})")
                print("\n📝 Trecho do Texto:")
                print(result.get('text', '').strip())
            
            print("-" * 60)
            print("="*60 + "\n")
            
        except KeyboardInterrupt:
            print("\nEncerrando o teste. Até logo!")
            break
        except Exception as e:
            print(f"\n❌ Ocorreu um erro durante a busca: {e}\n")

if __name__ == "__main__":
    # Configura um layout de logging simples para ver mensagens do SearchEngine
    logging.basicConfig(level=logging.WARNING, format="%(levelname)s: %(message)s")
    main()