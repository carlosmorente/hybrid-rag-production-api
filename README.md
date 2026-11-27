# Hybrid RAG Production API

API de generación aumentada por recuperación (*RAG*) diseñada para minimizar alucinaciones, mejorar la precisión de recuperación y optimizar costes de inferencia en entornos empresariales.

## Estructura del proyecto

- `app/main.py`: Endpoints REST asíncronos con FastAPI y validación estricta mediante Pydantic v2.
- `app/retriever.py`: Búsqueda híbrida (*Reciprocal Rank Fusion* sobre vectores densos y dispersos en Qdrant) + reordenamiento con *Cross-Encoder*.
- `app/router.py`: Enrutamiento dinámico de modelos según complejidad semántica y tamaño de contexto.
- `docker-compose.yml`: Orquestación de la API junto con instancia persistente de Qdrant.

## Características técnicas

- **Hybrid Search + RRF:** Combina similitud semántica (embeddings densos) con coincidencia léxica exacta (vectores dispersos).
- **Cross-Encoder Reranking:** Filtra y reordena los fragmentos candidatos antes de pasarlos al LLM.
- **Dynamic Model Routing:** Reduce el coste de APIs derivando consultas directas a modelos ligeros y consultas analíticas a modelos de razonamiento.

## Uso rápido

    pip install -r requirements.txt
    uvicorn app.main:app --reload
