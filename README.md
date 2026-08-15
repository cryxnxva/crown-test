# Crown Test Tasks

Тестовые задания для Crown (Краун). Выполнены задания **3** (RAG-система) и **4** (схема БД «Тендерная площадка»). Логика, алгоритмы и ключевой код описаны в [SOLUTION.md](SOLUTION.md).

## Структура репозитория

```
crown-test/
├── LICENSE                 # MIT License
├── README.md               # этот файл (запуск и применение)
├── SOLUTION.md             # логика, алгоритмы и код решений (задания 3 и 4)
├── db_schema/              # Задание 4: SQL-схема тендерной площадки
│   ├── 001_create_tables.sql
│   ├── 002_seed_data.sql
│   └── 003_analytics.sql
├── rag_service/            # Задание 3: RAG-сервис (FastAPI + ChromaDB)
├── data/company_regulation.md   # демо-документ для загрузки
├── tests/                  # 84 теста (pytest)
└── requirements*.txt
```

## Статус

| Задание | Технологии | Статус |
|---------|------------|--------|
| 3. RAG-система | Python 3.12, FastAPI, ChromaDB, sentence-transformers | готово |
| 4. Схема БД | PostgreSQL, SQL (DDL + 2 аналитических запроса) | готово |

---

## Задание 3: RAG-сервис

Сервис загружает текстовый документ, нарезает его на чанки, строит эмбеддинги
и сохраняет в векторную БД ChromaDB; по вопросу находит релевантные чанки и
генерирует ответ (извлекающий провайдер, без внешних API).

### Установка

Требуется Python 3.12.

```bash
python -m venv .venv
# Windows (PowerShell):   .venv\Scripts\Activate.ps1
# Linux/macOS:            source .venv/bin/activate
pip install -r requirements.txt
pip install -r requirements-dev.txt   # только для запуска тестов
```

> Первый запрос `/upload` или `/ask` скачает мультиязычную модель
> `paraphrase-multilingual-MiniLM-L12-v2` с Hugging Face (~400 МБ) и загрузит
> её в память; последующие запросы работают за десятки миллисекунд.

### CLI

```bash
python -m rag_service.main info                          # конфигурация и зависимости
python -m rag_service.main ingest --file data/company_regulation.md --source demo
python -m rag_service.main query "Сколько дней в неделю можно работать удалённо?"
python -m rag_service.main query "Сколько дней в неделю можно работать удалённо?" --json
```

### HTTP API

```bash
python -m uvicorn rag_service.main:app --host 127.0.0.1 --port 8000
```

| Метод | Путь | Тело | Назначение |
|-------|------|------|------------|
| `GET` | `/health` | — | Проверка живости: статус, модель, хранилище |
| `POST` | `/upload` | multipart (`file` + необязательные `title`, `source`) | Загрузка и индексация документа (лимит 10 МБ) |
| `POST` | `/ask` | JSON `{"question": "...", "top_k": 4}` | Ответ по базе знаний |

Примеры запросов (curl):

```bash
curl http://127.0.0.1:8000/health

curl -X POST -F "file=@data/company_regulation.md" -F "source=demo" \
     http://127.0.0.1:8000/upload

curl -X POST -H "Content-Type: application/json" \
     -d '{"question":"Сколько дней в неделю можно работать удалённо?","top_k":3}' \
     http://127.0.0.1:8000/ask
```

Ответ `/ask`: `question`, `answer` (цитата лучшего чанка + дополнительные
фрагменты), `confidence` (средний косинусный скор), `sources` (чанки с
`document_id`, `score`, `overlap_len`) и `elapsed_ms`.

### Конфигурация

Параметры задаются переменными окружения с префиксом `RAG_` или файлом `.env`.
Неизвестные переменные отвергаются (`extra="forbid"`), чтобы опечатки не
замалчивались.

| Переменная | По умолчанию | Описание |
|------------|--------------|----------|
| `RAG_CHROMA_PATH` | `rag_service/.chroma` | каталог векторной БД |
| `RAG_COLLECTION_NAME` | `knowledge_base` | имя коллекции ChromaDB |
| `RAG_EMBEDDING_MODEL` | `paraphrase-multilingual-MiniLM-L12-v2` | модель эмбеддингов |
| `RAG_EMBEDDING_DEVICE` | `cpu` | устройство (`cpu`/`cuda`) |
| `RAG_CHUNK_SIZE` | `400` | размер чанка (символов) |
| `RAG_CHUNK_OVERLAP` | `100` | перекрытие между чанками |
| `RAG_TOP_K` | `4` | число извлекаемых чанков |
| `RAG_MIN_SCORE` | `0.25` | порог косинусного скора |
| `RAG_LLM_PROVIDER` | `extractive` | `extractive` или `openai` |
| `RAG_OPENAI_MODEL` | `gpt-4o-mini` | модель для `openai` |
| `RAG_OPENAI_API_KEY` | — | ключ OpenAI (только для `openai`) |

### Тесты

```bash
python -m pytest -q    # 84 теста
```

---

## Задание 4: Схема БД «Тендерная площадка»

Схема PostgreSQL в схеме `procurement`: таблицы `companies`, `tenders`, `lots`,
`contractors`, `bids` с внешними ключами, CHECK-ограничениями, триггерами и
индексами, плюс 2 аналитических запроса.

### Применение SQL-скриптов

Скрипты применяются по порядку (после создания базы данных, например `tenders`):

```bash
psql -U postgres -d tenders -f db_schema/001_create_tables.sql
psql -U postgres -d tenders -f db_schema/002_seed_data.sql
psql -U postgres -d tenders -f db_schema/003_analytics.sql
```

- `001_create_tables.sql` — DDL (обёрнут в транзакцию, идемпотентный для схемы).
- `002_seed_data.sql` — демо-данные; перезапускаемый: `TRUNCATE ... RESTART IDENTITY CASCADE`.
- `003_analytics.sql` — два аналитических запроса с документированными ожидаемыми результатами.

Все запросы в `003` обращаются к схеме явно (`procurement.*`) и не зависят от `search_path`.
Синтаксис всех трёх скриптов валидирован парсером `pglast` (та же грамматика,
что у PostgreSQL); ожидаемые результаты аналитики подтверждены симуляцией на
данных сида (см. `db_schema/README.md` и комментарии в `003_analytics.sql`).
