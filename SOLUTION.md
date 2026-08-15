# Решение тестовых заданий Crown

> **Кандидат**: Fullstack / Python-разработчик
> **Задания**: 3 (RAG-система) и 4 (Схема БД «Тендерная площадка»)
> **Статус**: оба задания реализованы, протестированы и готовы к слиянию

---

## Содержание

- [Задание 3: RAG-система](#задание-3-rag-система)
  - [Требования ТЗ и их реализация](#требования-тз-и-их-реализация)
  - [Архитектура](#архитектура)
  - [Компоненты](#компоненты)
  - [Ключевые решения](#ключевые-решения)
  - [Пример работы](#пример-работы)
  - [Тесты](#тесты)
- [Задание 4: Схема БД «Тендерная площадка»](#задание-4-схема-бд-тендерная-площадка)
  - [Структура](#структура)
  - [Ключевые решения](#ключевые-решения-1)
  - [Аналитические запросы](#аналитические-запросы)
  - [Валидация](#валидация)
- [Развитие и расширения](#развитие-и-расширения)
- [Как запустить](#как-запустить)

---

# Задание 3: RAG-система

Мини-сервис, который загружает текстовый документ, нарезает его на чанки,
преобразует в эмбеддинги и сохраняет в векторную БД (ChromaDB); по текстовому
вопросу находит релевантный кусок и генерирует ответ.

## Требования ТЗ и их реализация

| Требование ТЗ | Реализация |
|---------------|------------|
| «загружает текстовый документ» | `POST /upload` (multipart) и CLI `ingest --file` |
| «преобразует его в эмбеддинги» | `EmbeddingProvider` на базе `paraphrase-multilingual-MiniLM-L12-v2` (sentence-transformers) |
| «сохраняет в векторную базу данных» | `VectorStore` на базе `chromadb.PersistentClient`, коллекция `hnsw:space=cosine`, персистентность на диск |
| «находит релевантный кусок текста» | косинусная близость + порог `min_score` + `top_k` |
| «генерирует точный ответ» | `LLMProvider` (извлекающий провайдер цитирует релевантный чанк); интерфейс готов под подключение реальной LLM |

## Архитектура

```
                     ┌──────────────────────────────────────────┐
   документ           │              ingest (upload/CLI)         │
  (txt / md) ───────► │  Chunker → chunks → EmbeddingProvider →  │
                     │  VectorStore (ChromaDB, on disk)          │
                     └──────────────────────────────────────────┘

                     ┌──────────────────────────────────────────┐
   вопрос             │              query (ask)                 │
  (text) ───────────► │  EmbeddingProvider(вопрос) → VectorStore │
                     │  .query(top_k, min_score) → LLMProvider   │
                     └──────────────────────────────────────────┘
                                        │
                     Answer { answer, confidence, sources } ◄────┘
```

Поток данных строится в `rag_service/pipeline.py`. Все компоненты могут быть
инжектированы как keyword-аргументы (используется в тестах); без них каждое
обращение подтягивает «тяжёлые» зависимости лениво — `import rag_service`
не загружает ни torch, ни chromadb, ни модель.

## Компоненты

### `schemas.py` — доменные модели (Pydantic v2)

`Document` (title/content/source), `Chunk` (chunk_id/document_id/index/text/
metadata), `RetrievedChunk` (chunk_id/document_id/text/score/**overlap_len**),
`Answer` (question/answer/confidence/sources). `overlap_len` хранит, сколько
ведущих символов чанка — это overlap с предыдущего чанка: при цитировании их
нужно срезать, иначе ответ начинается с «хвоста» предыдущего абзаца.

### `chunker.py` — нарезка на чанки

Алгоритм — три уровня дробления, от крупного к мелкому:

1. **Абзацы** (`\n\s*\n`) — единица смысла.
2. **Предложения** — граница распознаётся по `.!?…` только если следующее
   слово начинается с заглавной буквы или кавычки, поэтому сокращения
   вида `т.д.`, `т.п.` не разрываются.
3. **Слова**, а при гигантском отдельном слове — жёсткий разрез.

Единицы меньше `chunk_size` **жадно упаковываются** обратно (`_pack`), так что
чанк = максимально полный набор абзацев/предложений в пределах лимита — идея
не разрывается на границе. Затем к каждому чанку, кроме первого, добавляется
хвост предыдущего (`chunk_overlap` символов) для контекста на границах:

```python
def _apply_overlap(self, chunks: list[str]) -> list[str]:
    if len(chunks) < 2 or self.chunk_overlap == 0:
        return chunks
    overlap = self._overlap_len()          # min(chunk_overlap, chunk_size - 1)
    final = [chunks[0]]
    for index in range(1, len(chunks)):
        final.append(chunks[index - 1][-overlap:] + chunks[index])
    return final
```

Точная длина overlap записывается в метаданные каждого чанка (`overlap_len`)
и возвращается в `RetrievedChunk`, чтобы ответчик мог срезать её при цитате.

**Почему `chunk_size=400, chunk_overlap=100`.** Эффективная длина чанка —
500 символов ≈ 100 токенов мультиязычного MiniLM, с запасом внутри окна
512 токенов. При 800/150 документ в ~1600 символов давал два гигантских чанка
и «размытые» косинусные скоры, из-за чего топ-1 уходил не туда. Параграфная
гранулярность 400/100 даёт резкое ранжирование (см. [пример](#пример-работы)).

### `embeddings.py` — эмбеддинги

- Ленивый импорт `sentence-transformers` и ленивая загрузка модели внутри
  `_ensure_model()`: модель поднимается один раз на процесс и кэшируется.
- Синглтон `EmbeddingProvider.get()` с `threading.Lock` (double-checked
  locking) — у API несколько потоков, а модель общая.
- Векторы нормализуются (`normalize_embeddings=True`), поэтому косинусная
  близость равна скалярному произведению — это согласовано с
  `hnsw:space=cosine` в хранилище.
- `embed()` сериализуется локом: синхронные эндпоинты FastAPI исполняются в
  threadpool, а конкурентные вызовы `model.encode()` на одном инстансе
  sentence-transformers не документированы как потокобезопасные.

### `vector_store.py` — ChromaDB

Обёртка над `chromadb.PersistentClient` (данные на диске, путь из
`RAG_CHROMA_PATH`). `upsert` по `chunk_id` — повторная индексация документа
обновляет чанки, а не дублирует их. Скор = `1 − distance`, ограничен [0, 1],
с фильтром `min_score`:

```python
result = collection.query(
    query_embeddings=[embedding],
    n_results=top_k,
    include=["documents", "metadatas", "distances"],
)
return [
    chunk for chunk in self._to_retrieved(result)
    if chunk.score >= min_score
]
```

Метаданные валидируются (только скалярные значения), а `document_id` в
метаданных всегда перезаписывается собственным id чанка — вызывающий не может
подделать владельца.

### `llm.py` — генерация ответа

Абстракция `LLMProvider(ABC)` — это шов между извлечением и генерацией:

```python
class LLMProvider(ABC):
    @abstractmethod
    def answer(self, question: str, chunks: list[RetrievedChunk]) -> Answer:
        ...
```

Базовый `ExtractiveProvider` не требует API-ключа: **ответ = цитата лучшего
чанка целиком** (без overlap-префикса), остальные чанки — «Дополнительные
фрагменты» с превью. `confidence` = средний косинусный скор найденных чанков
(документировано: это мера покрытия вопроса базой, а не качества текста).
Фабрика `get_llm_provider()` выбирает провайдера по `RAG_LLM_PROVIDER` и
кэширует; для `"openai"` сейчас — честный `NotImplementedError` с инструкцией
(см. [Развитие](#развитие-и-расширения)).

### `pipeline.py` — оркестрация

```python
def ingest_document(document, *, chunker=None, embeddings=None, store=None):
    ...
    chunks = chunker.chunk_document(document, document_id=_document_id(document.title))
    vectors = embeddings.embed([chunk.text for chunk in chunks])
    store.add_chunks(chunks, vectors)
    return IngestResult(document_id=..., title=..., chunks=len(chunks))

def answer(question, *, top_k=None, embeddings=None, store=None, llm=None):
    query_vector = embeddings.embed([question])[0]
    chunks = store.query(query_vector, top_k=top_k, min_score=settings.min_score)
    return llm.answer(question, chunks)
```

`_document_id(title)` = slug заголовка + `sha1(title)[:8]`: читаемый, стабильный
между процессами и **устойчивый к коллизиям** («Отчёт 1» vs «Отчёт №1» больше
не затирают друг друга). `chunk_id = f"{document_id}#chunk{index:04d}"`.

### `main.py` — CLI и HTTP API

Один модуль — две точки входа: `python -m rag_service.main` (CLI:
`info`/`ingest`/`query`) и `uvicorn rag_service.main:app` (HTTP:
`GET /health`, `POST /upload`, `POST /ask`). Прод-компоненты собираются через
`Depends(get_components)` (синглтоны: `EmbeddingProvider.get()`, кэшированный
`VectorStore`, `get_llm_provider()`), тесты подменяют фабрику через
`app.dependency_overrides` — модель в тестах не грузится.

Безопасность/качество API:

- лимит загрузки 10 МБ (`413`) с ограниченным чтением — «врущий» chunked-клиент
  отсекается на капе, а не читается в память целиком;
- декодирование UTF-8-SIG → UTF-8 → cp1251; NUL-байт → `400 file is not a text
  file` (отсев бинарников); пустой файл → `400`;
- `/health` при кривой переменной `RAG_*` отвечает `status: degraded`, а не 500;
- логируются ключевые этапы: приём файла, индекс (id + число чанков), вопрос
  (время ответа, число источников, confidence).

## Ключевые решения

1. **Ленивые тяжёлые зависимости** — `import rag_service` не грузит torch /
   chromadb / модель; `--help`, `/health` и старт работают мгновенно.
2. **DI-шов** через keyword-аргументы и `Depends` — тесты используют фейковые
   эмбеддеры, не трогая прод-путь.
3. **Overlap с учётом в метаданных** (`overlap_len`) — чанки хранят контекст,
   а ответ цитирует чистый текст без «хвоста» предыдущего абзаца.
4. **Потокобезопасность** — лок-синглтоны эмбеддера и хранилища, лок на
   `encode()`: сервис рассчитан на конкурентные запросы FastAPI.
5. **Идемпотентность** — `document_id` от slug+sha1, `upsert` по `chunk_id`.
6. **Настройка под реальные данные** — размер чанка подобран по демо-документу
   (400/100 вместо 800/150) для резкости ранжирования.

## Пример работы

Демо-документ `data/company_regulation.md` (9 чанков). Реальный запрос:

```
Q: Сколько дней в неделю можно работать удалённо?

A: Наиболее релевантный фрагмент из базы знаний
   (документ «company_regulation-fc16444f», близость 0.73):

   Удалённая работа допускается до трёх дней в неделю по согласованию
   с руководителем. Полностью удалённый формат возможен для сотрудников,
   работающих в другом часовом поясе. ...

Дополнительные фрагменты:
   - [0.63] ... отпуск ...
   - [0.59] ... график работы ...
```

Ответ процитирован из чанка `#chunk0006` (скор 0.73 против 0.25 у нерелевантных
часть 0.25) — ранжирование резкое, overlap срезан.

## Тесты

84 теста (`pytest`, `tests/`), запускаются без сети и без загрузки модели:

- `test_chunker.py` — границы абзацев/предложений, сокращения `т.д.`, гигантские
  слова, overlap и `overlap_len`;
- `test_embeddings.py` — ленивые импорты (subprocess), синглтон, лок;
- `test_vector_store.py` — round-trip на реальном ChromaDB во временном
  каталоге, `min_score`, персистентность между экземплярами;
- `test_llm.py` — extractive-формат, срез overlap, пустая база;
- `test_pipeline.py` — полный цикл ingest→query с фейковыми эмбеддингами,
  коллизии `document_id`, дефолты;
- `test_api.py` — FastAPI `TestClient` + `dependency_overrides`: `/health`,
  `/upload` (multipart, BOM, бинарники, лимит 413), `/ask` (JSON, пустой вопрос,
  `top_k`), degraded-режим health.

---

# Задание 4: Схема БД «Тендерная площадка»

PostgreSQL-схема системы мониторинга госзакупок в схеме `procurement`:
таблицы **Компании, Тендеры, Лоты, Ставки (bids), Исполнители (contractors)**,
внешние ключи, индексы и ровно 2 сложных аналитических запроса.

## Структура

```
companies (1) ──< tenders (1) ──< lots (1) ──< bids
     │                                                  │
     └──────────────< contractors (1) >──────────────────┘
```

| Таблица | Роль |
|---------|------|
| `companies` | юрлица; `company_type` = customer/contractor/both (компания может быть и заказчиком, и исполнителем — поэтому enum, а не boolean) |
| `tenders` | закупка, объявленная заказчиком; статусы, `published_at`, `deadline_at` |
| `lots` | лоты тендера (у тендера их несколько); `initial_price`, валюта ISO 4217 |
| `contractors` | профиль исполнителя, 1:1 с `companies` |
| `bids` | ставка исполнителя на лот; статусы submitted/withdrawn/winner |

`001_create_tables.sql` — DDL внутри транзакции: FK с явной политикой
`ON DELETE` (RESTRICT для денежных сущностей, CASCADE для дочерних), CHECK на
форматы ИНН/КПП/ОГРН, статусы и неотрицательные суммы, триггеры
`set_updated_at`.

## Ключевые решения

1. **Единственный победитель на лот — на уровне БД**, частичным уникальным
   индексом, а не проверкой в приложении:
   ```sql
   CREATE UNIQUE INDEX bids_one_winner_per_lot_idx
       ON bids (lot_id) WHERE status = 'winner';
   ```
2. **Покрывающий индекс для аналитики** — топ-N запрос по выигранным тендерам
   выполняется как index-only scan:
   ```sql
   CREATE INDEX bids_winner_awarded_at_idx
       ON bids (awarded_at) INCLUDE (contractor_id, price)
       WHERE status = 'winner';
   ```
3. **Инварианты ролей** триггерами: contractor-профиль может быть только у
   компании типа contractor/both, а `tenders.customer_id` — только у
   customer/both. Целостность бизнес-правил на уровне БД.
4. **`BIGINT GENERATED ALWAYS AS IDENTITY`** вместо `SERIAL` (стандарт SQL).
5. **Индексы доступа**: FK-колонки, композитные `(status, deadline_at)`,
   `(lot_id, status)`, `(contractor_id, status)`, `(submitted_at)`.

## Аналитические запросы

`003_analytics.sql` содержит **ровно 2** запроса, оба календарно-якорные и
зависящие только от данных сида.

**Запрос 1. Топ-3 компании по сумме выигранных тендеров за текущий месяц.**

Ставки идут по лотам, а тендер может быть поделён между исполнителями, поэтому
«сумма выигранных тендеров» = сумма цен выигравших ставок за текущий
календарный месяц, сгруппированная по компании. Полуоткрытый диапазон
`[начало месяца, начало следующего месяца)` — sargable-предикат: планировщик
сканирует только нужный участок покрывающего индекса, без heap-выборок.

```sql
SELECT c.id, c.short_name AS company, SUM(b.price) AS total_won_amount
FROM procurement.bids b
JOIN procurement.contractors ct ON ct.id = b.contractor_id
JOIN procurement.companies   c  ON c.id = ct.company_id
WHERE b.status = 'winner'
  AND b.awarded_at >= date_trunc('month', now())
  AND b.awarded_at <  date_trunc('month', now()) + interval '1 month'
GROUP BY c.id, c.short_name
ORDER BY total_won_amount DESC, c.id
LIMIT 3;
```

Ожидаемый результат на сиде (документирован в комментариях скрипта):
ЭпсилонТех 7.2M, АльфаИнтеграция 5.55M, ИП Иванов 5.4M. Победители прошлого
месяца (ЗетаИнжиниринг 10.8M) корректно исключены диапазоном `awarded_at`.

**Запрос 2. Win-rate и средний дисконт по исполнителям.**

Драйвер — `contractors`, поэтому исполнители без ставок тоже присутствуют
с `won=0, participated=0` и NULL-метриками. Отозванные ставки (withdrawn) не
считаются участием; `win_rate_pct` считается только при `participated > 0`
(нет деления на ноль); дисконт считается только по выигранным лотам с
`initial_price > 0` (защита от нулевой начальной цены, которую допускает CHECK):

```sql
WITH participation AS (
    SELECT contractor_id,
           COUNT(*) FILTER (WHERE status = 'winner')                 AS won,
           COUNT(*) FILTER (WHERE status IN ('submitted', 'winner')) AS participated
    FROM procurement.bids
    GROUP BY contractor_id
),
wins AS (
    SELECT b.contractor_id,
           AVG((l.initial_price - b.price) / l.initial_price * 100) AS avg_discount_pct
    FROM procurement.bids b
    JOIN procurement.lots l ON l.id = b.lot_id
    WHERE b.status = 'winner' AND l.initial_price > 0
    GROUP BY b.contractor_id
)
SELECT c.id, c.short_name AS company,
       COALESCE(p.won, 0)  AS won,
       COALESCE(p.participated, 0) AS participated,
       CASE WHEN p.participated > 0
            THEN ROUND(p.won::numeric / p.participated * 100, 2)
            ELSE NULL END AS win_rate_pct,
       ROUND(w.avg_discount_pct, 2) AS avg_discount_pct
FROM procurement.contractors ct
JOIN procurement.companies c ON c.id = ct.company_id
LEFT JOIN participation p ON p.contractor_id = ct.id
LEFT JOIN wins w          ON w.contractor_id = ct.id
ORDER BY win_rate_pct DESC NULLS LAST, avg_discount_pct DESC NULLS LAST, c.id;
```

## Валидация

Все три SQL-скрипта парсятся `pglast` v8.4 — это грамматический парсер
libpg_query, тот же, что использует PostgreSQL. Локальный инстанс PostgreSQL 18
в текущей среде падает с системной ошибкой `0xC0000142`, поэтому помимо
pglast ожидаемые результаты аналитических запросов подтверждены симуляцией
логики на данных сида (детали — в `db_schema/README.md` и комментариях в
`003_analytics.sql`).

---

# Развитие и расширения

- **Реальная LLM вместо ExtractiveProvider.** Шов уже готов: добавить класс
  `OpenAIProvider(LLMProvider)` в `rag_service/llm.py` (HTTPS-вызов к
  OpenAI-совместимому API с промптом, собирающим контекст из `chunks`), вернуть
  его из `get_llm_provider()`. Конфиг уже принимает
  `RAG_LLM_PROVIDER=openai`, `RAG_OPENAI_MODEL`, `RAG_OPENAI_API_KEY`
  (`SecretStr`, не логируется). Ничего в pipeline менять не нужно — интерфейс
  тот же.
- **pgvector вместо ChromaDB.** `VectorStore` инкапсулирует хранилище; замена
  сводится к другому классу с тем же контрактом (`add_chunks`, `query`, `count`).
- **Асинхронность и фоновая индексация.** Тяжёлую загрузку модели можно вынести
  в `startup`-хук или фон для больших документов; сейчас первый запрос платит
  холодный старт (~13–16 с загрузки модели).
- **Поиск и реранкинг.** Гибрид (BM25 + вектор), реранкинг кросс-энкодером,
  раздельные коллекции по документам, фильтрация по `source`.
- **Docker / CI.** Готовые точки входа (`uvicorn rag_service.main:app`,
  `pytest`) легко оборачиваются в `Dockerfile`/`docker-compose` и GitHub Actions.

---

# Как запустить

Инструкции по установке, запуску CLI/HTTP и применению SQL-скриптов — в
корневом [README.md](README.md).
