-- ============================================================================
-- Crown Test Task 4: Tender Platform schema -- analytical queries
-- ============================================================================
--
-- 1) Top-3 companies by total value of tenders won in the current month
-- 2) Per-contractor win-rate and average price reduction (discount) vs the
--    initial lot price
--
-- Both queries are written against the seed data in 002_seed_data.sql and
-- are calendar-month-anchored via date_trunc('month', now()).
--
-- All table references are schema-qualified, so the script runs as-is
-- without relying on search_path.
-- ============================================================================

-- ---------------------------------------------------------------------------
-- Query 1. Топ-3 компании по сумме выигранных тендеров за текущий месяц
-- ---------------------------------------------------------------------------
-- Bidding happens per lot and a tender may be split across contractors
-- (e.g. tender 1: lot 1 -> АльфаИнтеграция, lot 2 -> БетаСофт), so "value
-- of won tenders" is implemented as the sum of winning bids' prices in the
-- current calendar month, grouped by the company behind the contractor.
--
-- The WHERE clause uses a half-open range [start of month, start of next
-- month) -- a sargable predicate that lets the planner scan only the
-- relevant part of bids_winner_awarded_at_idx (a partial covering index:
-- awarded_at + INCLUDE (contractor_id, price) WHERE status = 'winner').
-- The SELECT/GROUP BY columns (contractor_id, price) are all in the index,
-- so the scan needs no heap fetches once the pages are all-visible
-- (after VACUUM on a freshly seeded table). The awards are filtered by
-- month bounds only, not by now(), so the result is stable across the
-- whole calendar month.

SELECT c.id          AS company_id,
       c.short_name  AS company,
       SUM(b.price)  AS total_won_amount
FROM procurement.bids        b
JOIN procurement.contractors ct ON ct.id = b.contractor_id
JOIN procurement.companies   c  ON c.id  = ct.company_id
WHERE b.status = 'winner'
  AND b.awarded_at >= date_trunc('month', now())
  AND b.awarded_at <  date_trunc('month', now()) + interval '1 month'
GROUP BY c.id, c.short_name
ORDER BY total_won_amount DESC, c.id
LIMIT 3;

-- Expected result on the demo seed (calibrated in 002_seed_data.sql):
--   ЭпсилонТех       7,200,000.00
--   АльфаИнтеграция  5,550,000.00   (4,200,000 lot 1 + 1,350,000 lot 4)
--   ИП Иванов        5,400,000.00
-- Previous-month winners (ЗетаИнжиниринг 10,800,000 etc.) are excluded by
-- the awarded_at range -- a query without this filter would return them and
-- produce a wrong top-3.

-- ---------------------------------------------------------------------------
-- Query 2. Win-rate и средний дисконт по исполнителям
-- ---------------------------------------------------------------------------
-- For every contractor profile (including those who never bid):
--   * won          -- number of lots won
--   * participated -- number of lots bid on (submitted + winner; withdrawn
--                    bids are excluded: a retracted bid is not participation)
--   * win_rate_pct -- won / participated * 100; NULL when the contractor has
--                    no effective participation (no bids at all, or only
--                    withdrawn ones) -- never a division by zero
--   * avg_discount_pct -- average price reduction the contractor offered on
--                    their WON lots, relative to the lot's initial price:
--                    (initial_price - bid_price) / initial_price * 100
--                    NULL when the contractor won nothing
--
-- The result is driven FROM contractors, so contractors without bids still
-- appear with won = participated = 0 and NULL rates. The initial_price > 0
-- guard protects against a zero initial price (the CHECK in the DDL allows
-- 0); wins on such lots are still counted in `won` but contribute no
-- discount, which is why the filter lives in the wins CTE.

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
    WHERE b.status = 'winner'
      AND l.initial_price > 0
    GROUP BY b.contractor_id
)
SELECT c.id AS company_id,
       c.short_name  AS company,
       COALESCE(p.won, 0)           AS won,
       COALESCE(p.participated, 0)  AS participated,
       CASE WHEN p.participated > 0
            THEN ROUND(p.won::numeric / p.participated * 100, 2)
            ELSE NULL
       END                          AS win_rate_pct,
       ROUND(w.avg_discount_pct, 2) AS avg_discount_pct
FROM procurement.contractors ct
JOIN procurement.companies   c  ON c.id = ct.company_id
LEFT JOIN participation p ON p.contractor_id = ct.id
LEFT JOIN wins w          ON w.contractor_id = ct.id
ORDER BY win_rate_pct DESC NULLS LAST, avg_discount_pct DESC NULLS LAST, c.id;

-- Expected highlights on the demo seed:
--   ИП Иванов        won 1/1    -> win-rate 100.00%, discount 10.00%
--   БетаСофт         won 2/5    -> win-rate  40.00%, discount 10.00%
--   АльфаИнтеграция  won 2/6    -> win-rate  33.33%, discount 13.00%
--   ЗетаИнжиниринг   won 1/3    -> win-rate  33.33%, discount 10.00%
--   ДжиСистемс       won 1/5    -> win-rate  20.00%, discount 15.00%
--   ТехноПром        won 0/2    -> win-rate   0.00%, discount NULL
