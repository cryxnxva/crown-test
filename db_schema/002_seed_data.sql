-- ============================================================================
-- Crown Test Task 4: Tender Platform schema -- demo seed data
-- ============================================================================
--
-- Covers the scenarios required by the analytical queries:
--   1) Tenders won in the CURRENT calendar month   (tenders 1..4)
--      -> hits the "top-3 companies by won amount last month" query
--   2) Tenders won in PREVIOUS months              (tenders 5..6)
--      -> must NOT appear in that query
--   3) Lots with MULTIPLE bids                     (all won lots)
--      -> feeds the win-rate / discount analytics
--   4) An active tender with submitted bids, no winner yet  (tender 7)
--   5) A draft tender without bids                            (tender 8)
--
-- All dates are computed relative to now()/date_trunc('month', now()),
-- so the script produces correct demo data whenever it is run.
--
-- Explicit IDs are used for readability; GENERATED ALWAYS AS IDENTITY
-- requires OVERRIDING SYSTEM VALUE for that. Identity sequences are
-- re-synced at the end so later (implicit) inserts keep working.

BEGIN;

SET LOCAL search_path TO procurement;

-- Clear any previously seeded data. CASCADE reaches contractors, tenders,
-- lots and bids transitively via FKs; RESTART IDENTITY resets all five
-- identity sequences (setval() below re-syncs them to explicit IDs).
TRUNCATE TABLE procurement.companies RESTART IDENTITY CASCADE;

-- ---------------------------------------------------------------------------
-- companies
-- type 'customer'   -- announce tenders
-- type 'contractor' -- bid on lots
-- type 'both'       -- both sides
-- ---------------------------------------------------------------------------

INSERT INTO companies (id, full_name, short_name, inn, kpp, ogrn, company_type, region, website)
OVERRIDING SYSTEM VALUE
VALUES
    (1,  'ООО «Государственные Закупки Москва»', 'ГосЗакупки-Москва', '7701234567', '770101001', '1027700132195', 'customer',   'Москва',    'zakupki-msk.ru'),
    (2,  'ГБУ «Центр Здравоохранения»',           'ЗдравЦентр',        '7725012345', '772501001', '1037700012345', 'customer',   'Москва',    'medcenter.ru'),
    (3,  'АО «Транспортная Система»',             'ТрансСистема',      '7810123456', '781001001', '1027809234567', 'customer',   'Санкт-Петербург', 'trans-sys.ru'),
    (4,  'ФГУП «Энергосети Регион»',              'Энергосети',        '7709876543', '770901001', '1037710234567', 'customer',   'Москва',    'energoseti.ru'),
    (5,  'МБУ «Городское Хозяйство»',             'ГорХозяйство',      '5023456789', '502301001', '1045027123456', 'customer',   'Московская область', 'gorhoz.ru'),
    (6,  'ГКУ «Цифровые Технологии»',             'ЦифрТех',           '7712345678', '771201001', '1027701234567', 'customer',   'Москва',    'digital-gku.ru'),
    (7,  'ООО «Альфа Интеграция»',                'АльфаИнтеграция',   '7713456789', '771301001', '1037701234567', 'contractor', 'Москва',    'alfaintegr.ru'),
    (8,  'ООО «Бета Софт»',                       'БетаСофт',          '7705567890', '770501001', '1027755551234', 'contractor', 'Москва',    'betasoft.ru'),
    (9,  'АО «Гамма Строй»',                      'ГаммаСтрой',        '7812345678', '781201001', '1037800123456', 'contractor', 'Санкт-Петербург', 'gammastroi.ru'),
    (10, 'ООО «Дельта Системы»',                  'ДельтаСистемы',     '7715678901', '771501001', '1047701234567', 'contractor', 'Москва',    'deltasys.ru'),
    (11, 'ИП Иванов Иван Иванович',               'ИП Иванов',         '770112345678', NULL,       '315770000123456', 'contractor', 'Москва',    NULL),
    (12, 'ООО «Эпсилон Тех»',                     'ЭпсилонТех',        '7723456789', '772301001', '1037721234567', 'contractor', 'Москва',    'epsilont.ru'),
    (13, 'АО «ТехноПром»',                        'ТехноПром',         '7706789012', '770601001', '1027702345678', 'both',       'Москва',    'technoprom.ru'),
    (14, 'ООО «Джи Системс»',                     'ДжиСистемс',        '7717890123', '771701001', '1047741234567', 'contractor', 'Москва',    'gsys.ru'),
    (15, 'ООО «Зета Инжиниринг»',                 'ЗетаИнжиниринг',    '7708901234', '770801001', '1037703456789', 'contractor', 'Москва',    'zetain.ru');

-- ---------------------------------------------------------------------------
-- contractors (1:1 profile; company -> contractor id mapping used in bids):
--   company 7  -> contractor 1 | company 12 -> contractor 6
--   company 8  -> contractor 2 | company 13 -> contractor 7
--   company 9  -> contractor 3 | company 14 -> contractor 8
--   company 10 -> contractor 4 | company 15 -> contractor 9
--   company 11 -> contractor 5
-- ---------------------------------------------------------------------------

INSERT INTO contractors (id, company_id, rating, is_qualified)
OVERRIDING SYSTEM VALUE
VALUES
    (1, 7,  4.80, TRUE),
    (2, 8,  4.50, TRUE),
    (3, 9,  4.20, TRUE),
    (4, 10, 4.60, TRUE),
    (5, 11, 4.10, TRUE),
    (6, 12, 4.90, TRUE),
    (7, 13, 4.00, TRUE),
    (8, 14, 4.30, TRUE),
    (9, 15, 3.90, FALSE);

-- ---------------------------------------------------------------------------
-- tenders
-- Current month (awarded): 1..4   | Previous months (awarded): 5..6
-- Open for bids: 7                | Draft: 8
-- ---------------------------------------------------------------------------

INSERT INTO tenders (id, external_id, name, description, customer_id, status, source, published_at, deadline_at)
OVERRIDING SYSTEM VALUE
VALUES
    (1, '44fz-000001', 'Поставка серверного оборудования',   'Замена парка серверов в ЦОД',       1, 'won', '44-fz',
     now() - interval '30 days', now() - interval '6 days'),
    (2, '44fz-000002', 'Разработка ИТ-платформы',            'Внедрение электронной очереди',     2, 'won', '44-fz',
     now() - interval '30 days', now() - interval '6 days'),
    (3, '223fz-000001', 'Модернизация АСУ ТП',               'Модернизация диспетчерской',        3, 'won', '223-fz',
     now() - interval '30 days', now() - interval '6 days'),
    (4, '44fz-000003', 'Реконструкция подстанции',           'Замена силовых трансформаторов',    4, 'won', '44-fz',
     now() - interval '30 days', now() - interval '6 days'),
    (5, '44fz-000004', 'Капитальный ремонт дорог',           'Ямочный ремонт городских дорог',    5, 'won', '44-fz',
     now() - interval '60 days', now() - interval '36 days'),
    (6, '44fz-000005', 'Разработка мобильного приложения',   'Приложение для записи к врачу',     6, 'won', '44-fz',
     now() - interval '60 days', now() - interval '36 days'),
    (7, '223fz-000002', 'Импортозамещение ПО',               'Замена зарубежного ПО на СБИС/1С',  1, 'active', '223-fz',
     now() - interval '15 days', now() + interval '10 days'),
    (8, '44fz-000006', 'Аудит информационной безопасности',  'Аудит ИБ по ИСПДн',                 3, 'draft', '44-fz',
     NULL, NULL);

-- ---------------------------------------------------------------------------
-- lots
-- ---------------------------------------------------------------------------

INSERT INTO lots (id, tender_id, lot_number, name, description, initial_price, currency, category)
OVERRIDING SYSTEM VALUE
VALUES
    (1,  1, 1, 'Серверы x86',                'Высоконагруженные серверы 2U',        5000000.00, 'RUB', 'Оборудование'),
    (2,  1, 2, 'СХД и ленточная библиотека', 'Система хранения данных',             3000000.00, 'RUB', 'Оборудование'),
    (3,  2, 1, 'Разработка ПО',              'Электронная очередь (backend)',       2000000.00, 'RUB', 'Разработка ПО'),
    (4,  2, 2, 'Интеграция с ЕГИСЗ',         'Интеграционные шины',                 1500000.00, 'RUB', 'Разработка ПО'),
    (5,  3, 1, 'АСУ ТП диспетчерская',       'SCADA и контроллеры',                 8000000.00, 'RUB', 'Автоматизация'),
    (6,  3, 2, 'СКУД и видеонаблюдение',     'Система контроля доступа',            4000000.00, 'RUB', 'Автоматизация'),
    (7,  4, 1, 'Реконструкция подстанции',   'Трансформаторы 110/10 кВ',            6000000.00, 'RUB', 'Строительство'),
    (8,  5, 1, 'Ремонт дорог (Южный округ)', 'Асфальтирование 12 км',              10000000.00, 'RUB', 'Строительство'),
    (9,  5, 2, 'Ремонт дорог (Северный округ)', 'Асфальтирование 8 км',             7000000.00, 'RUB', 'Строительство'),
    (10, 6, 1, 'Мобильное приложение',       'iOS/Android приложение',             12000000.00, 'RUB', 'Разработка ПО'),
    (11, 7, 1, 'Офисный пакет и почта',      'Импортозамещение офисного ПО',        3500000.00, 'RUB', 'Разработка ПО'),
    (12, 7, 2, 'Серверные ОС',               'Лицензии ОС на 500 серверов',         2500000.00, 'RUB', 'Разработка ПО'),
    (13, 8, 1, 'Аудит ИБ',                   'Аудит по приказу №31',                9000000.00, 'RUB', 'Аналитика');

-- ---------------------------------------------------------------------------
-- bids
-- Current-month awards are placed at date_trunc('month', now()) + 2 days,
-- previous-month awards at date_trunc('month', now()) - 2 days -- this keeps
-- the two groups in different calendar months regardless of run date.
--
-- Winning bids are submitted at the month start (trunc), losing bids on
-- current-month lots at trunc + 1 day: strictly after the winner's
-- submission and before the award, always inside the current month.
--
-- Note: tenders' deadline_at is anchored to now() (realism), while awards
-- anchor to the month boundary (query stability). No CHECK constraint ties
-- awarded_at to deadline_at, and the demo analytics do not depend on that
-- ordering, so the two anchors may differ near month boundaries.
-- ---------------------------------------------------------------------------

INSERT INTO bids (id, lot_id, contractor_id, price, status, submitted_at, awarded_at)
OVERRIDING SYSTEM VALUE
VALUES
    -- tender 1 (current month)
    (1,  1, 1, 4200000.00, 'winner',
     date_trunc('month', now()), date_trunc('month', now()) + interval '2 days'),
    (2,  1, 3, 4650000.00, 'submitted', date_trunc('month', now()) + interval '1 day', NULL),
    (3,  1, 4, 4850000.00, 'submitted', date_trunc('month', now()) + interval '1 day', NULL),
    (4,  2, 2, 2700000.00, 'winner',
     date_trunc('month', now()), date_trunc('month', now()) + interval '2 days'),
    (5,  2, 1, 2850000.00, 'submitted', date_trunc('month', now()) + interval '1 day', NULL),
    (6,  2, 8, 2950000.00, 'submitted', date_trunc('month', now()) + interval '1 day', NULL),
    -- tender 2 (current month)
    (7,  3, 3, 1800000.00, 'winner',
     date_trunc('month', now()), date_trunc('month', now()) + interval '2 days'),
    (8,  3, 4, 1900000.00, 'submitted', date_trunc('month', now()) + interval '1 day', NULL),
    (9,  3, 9, 1950000.00, 'submitted', date_trunc('month', now()) + interval '1 day', NULL),
    (10, 4, 1, 1350000.00, 'winner',
     date_trunc('month', now()), date_trunc('month', now()) + interval '2 days'),
    (11, 4, 2, 1450000.00, 'submitted', date_trunc('month', now()) + interval '1 day', NULL),
    -- tender 3 (current month)
    (12, 5, 6, 7200000.00, 'winner',
     date_trunc('month', now()), date_trunc('month', now()) + interval '2 days'),
    (13, 5, 1, 7500000.00, 'submitted', date_trunc('month', now()) + interval '1 day', NULL),
    (14, 5, 7, 7700000.00, 'submitted', date_trunc('month', now()) + interval '1 day', NULL),
    (15, 5, 3, 7800000.00, 'submitted', date_trunc('month', now()) + interval '1 day', NULL),
    (16, 6, 4, 3600000.00, 'winner',
     date_trunc('month', now()), date_trunc('month', now()) + interval '2 days'),
    (17, 6, 2, 3750000.00, 'submitted', date_trunc('month', now()) + interval '1 day', NULL),
    (18, 6, 9, 3900000.00, 'submitted', date_trunc('month', now()) + interval '1 day', NULL),
    -- tender 4 (current month)
    (19, 7, 5, 5400000.00, 'winner',
     date_trunc('month', now()), date_trunc('month', now()) + interval '2 days'),
    (20, 7, 3, 5600000.00, 'submitted', date_trunc('month', now()) + interval '1 day', NULL),
    (21, 7, 6, 5800000.00, 'submitted', date_trunc('month', now()) + interval '1 day', NULL),
    (22, 7, 8, 5900000.00, 'submitted', date_trunc('month', now()) + interval '1 day', NULL),
    -- tender 5 (previous month)
    (23, 8, 8, 8500000.00, 'winner',
     date_trunc('month', now()) - interval '4 days', date_trunc('month', now()) - interval '2 days'),
    (24, 8, 1, 8900000.00, 'submitted', date_trunc('month', now()) - interval '5 days', NULL),
    (25, 8, 6, 9200000.00, 'submitted', date_trunc('month', now()) - interval '6 days', NULL),
    (26, 8, 7, 9500000.00, 'submitted', date_trunc('month', now()) - interval '6 days', NULL),
    (27, 9, 2, 6300000.00, 'winner',
     date_trunc('month', now()) - interval '4 days', date_trunc('month', now()) - interval '2 days'),
    (28, 9, 4, 6500000.00, 'submitted', date_trunc('month', now()) - interval '5 days', NULL),
    (29, 9, 8, 6800000.00, 'submitted', date_trunc('month', now()) - interval '5 days', NULL),
    -- tender 6 (previous month)
    (30, 10, 9, 10800000.00, 'winner',
     date_trunc('month', now()) - interval '4 days', date_trunc('month', now()) - interval '2 days'),
    (31, 10, 6, 11100000.00, 'submitted', date_trunc('month', now()) - interval '5 days', NULL),
    (32, 10, 2, 11500000.00, 'submitted', date_trunc('month', now()) - interval '6 days', NULL),
    -- tender 7 (active, no winner yet)
    (33, 11, 1, 3300000.00, 'submitted', now() - interval '5 days', NULL),
    (34, 11, 4, 3200000.00, 'submitted', now() - interval '4 days', NULL),
    (35, 11, 6, 3400000.00, 'submitted', now() - interval '3 days', NULL),
    (36, 12, 3, 2400000.00, 'submitted', now() - interval '4 days', NULL),
    (37, 12, 8, 2300000.00, 'submitted', now() - interval '2 days', NULL);

-- ---------------------------------------------------------------------------
-- Re-sync identity sequences (explicit IDs via OVERRIDING SYSTEM VALUE
-- do not advance the underlying sequences)
-- ---------------------------------------------------------------------------

SELECT setval('procurement.companies_id_seq',    (SELECT max(id) FROM procurement.companies));
SELECT setval('procurement.contractors_id_seq',  (SELECT max(id) FROM procurement.contractors));
SELECT setval('procurement.tenders_id_seq',      (SELECT max(id) FROM procurement.tenders));
SELECT setval('procurement.lots_id_seq',         (SELECT max(id) FROM procurement.lots));
SELECT setval('procurement.bids_id_seq',         (SELECT max(id) FROM procurement.bids));

COMMIT;
