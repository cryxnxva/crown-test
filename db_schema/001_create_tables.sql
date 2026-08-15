-- ============================================================================
-- Crown Test Task 4: Tender Platform schema
-- PostgreSQL DDL: tables, foreign keys, constraints, indexes
-- ============================================================================
--
-- Tables: companies, tenders, lots, contractors, bids
--
-- Naming: snake_case, plural table names, {table}_id PK columns.
-- Keys:   BIGINT IDENTITY (SQL standard), explicit FK with ON DELETE policy.
-- Guard:  CHECK constraints enforce status enums, formats (INN/KPP/OGRN)
--         and non-negative money amounts.
-- Indexes: FK columns, composite access paths and partial indexes for the
--         analytical queries (single winner per lot is enforced by a partial
--         UNIQUE index -- database-level integrity, not application-level).

BEGIN;

CREATE SCHEMA IF NOT EXISTS procurement;
-- LOCAL: reverts at COMMIT and does not leak into the rest of the session
SET LOCAL search_path TO procurement;

-- ---------------------------------------------------------------------------
-- Trigger to keep updated_at fresh on row updates
-- ---------------------------------------------------------------------------

CREATE OR REPLACE FUNCTION procurement.set_updated_at() RETURNS trigger AS $$
BEGIN
    NEW.updated_at = now();
    RETURN NEW;
END;
$$ LANGUAGE plpgsql;

-- ---------------------------------------------------------------------------
-- companies
-- One row per legal entity. A company may act as a customer (buyer),
-- a contractor (bidder) or both, which is why company_type is an enum
-- rather than a boolean.
-- ---------------------------------------------------------------------------

CREATE TABLE companies (
    id           BIGINT GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    full_name    TEXT        NOT NULL,
    short_name   TEXT,
    inn          VARCHAR(12) NOT NULL,
    kpp          VARCHAR(9),
    ogrn         VARCHAR(15),
    company_type TEXT        NOT NULL DEFAULT 'contractor'
                 CHECK (company_type IN ('customer', 'contractor', 'both')),
    region       TEXT,
    website      TEXT,
    created_at   TIMESTAMPTZ NOT NULL DEFAULT now(),
    updated_at   TIMESTAMPTZ NOT NULL DEFAULT now(),
    -- INN: 10 digits for legal entities, 12 for individual entrepreneurs
    -- OGRN: 13 digits for legal entities, 15 (OGRNIP) for individual entrepreneurs
    CONSTRAINT companies_inn_format  CHECK (inn ~ '^\d{10}(\d{2})?$'),
    CONSTRAINT companies_kpp_format  CHECK (kpp IS NULL OR kpp ~ '^\d{9}$'),
    CONSTRAINT companies_ogrn_format CHECK (ogrn IS NULL OR ogrn ~ '^\d{13}(\d{2})?$'),
    CONSTRAINT companies_inn_unique  UNIQUE (inn)
);

COMMENT ON TABLE companies IS
    'Legal entities participating in procurement as customers and/or contractors';

-- ---------------------------------------------------------------------------
-- tenders
-- A procurement procedure announced by a customer (company_type = customer).
-- ---------------------------------------------------------------------------

CREATE TABLE tenders (
    id           BIGINT GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    external_id  VARCHAR(64),
    name         TEXT        NOT NULL,
    description  TEXT,
    customer_id  BIGINT      NOT NULL REFERENCES companies (id)
                             ON DELETE RESTRICT,
    status       TEXT        NOT NULL DEFAULT 'published'
                 CHECK (status IN ('draft', 'published', 'active',
                                   'evaluation', 'won', 'cancelled')),
    source       TEXT
                 CHECK (source IN ('44-fz', '223-fz', 'commercial')),
    published_at TIMESTAMPTZ,
    deadline_at  TIMESTAMPTZ,
    created_at   TIMESTAMPTZ NOT NULL DEFAULT now(),
    updated_at   TIMESTAMPTZ NOT NULL DEFAULT now(),
    CONSTRAINT tenders_external_id_unique UNIQUE (external_id),
    -- deadline cannot be earlier than publication
    CONSTRAINT tenders_deadline_after_publish CHECK (
        deadline_at IS NULL OR published_at IS NULL OR deadline_at > published_at
    )
);

CREATE INDEX tenders_customer_id_idx    ON tenders (customer_id);
CREATE INDEX tenders_status_deadline_idx ON tenders (status, deadline_at);
CREATE INDEX tenders_published_at_idx    ON tenders (published_at);

CREATE TRIGGER tenders_set_updated_at
    BEFORE UPDATE ON tenders
    FOR EACH ROW EXECUTE FUNCTION procurement.set_updated_at();

CREATE TRIGGER companies_set_updated_at
    BEFORE UPDATE ON companies
    FOR EACH ROW EXECUTE FUNCTION procurement.set_updated_at();

-- ---------------------------------------------------------------------------
-- Cross-table invariants (DB-level, not application-level):
--  * a contractors row may only exist for a company typed as contractor/both
--  * a tenders.customer_id must point to a company typed as customer/both
-- ---------------------------------------------------------------------------

CREATE OR REPLACE FUNCTION procurement.enforce_contractor_type() RETURNS trigger AS $$
BEGIN
    IF (SELECT company_type FROM procurement.companies WHERE id = NEW.company_id)
       NOT IN ('contractor', 'both') THEN
        RAISE EXCEPTION 'company % is not a contractor', NEW.company_id
            USING ERRCODE = 'check_violation';
    END IF;
    RETURN NEW;
END;
$$ LANGUAGE plpgsql;

CREATE OR REPLACE FUNCTION procurement.enforce_customer_type() RETURNS trigger AS $$
BEGIN
    IF (SELECT company_type FROM procurement.companies WHERE id = NEW.customer_id)
       NOT IN ('customer', 'both') THEN
        RAISE EXCEPTION 'company % is not a customer', NEW.customer_id
            USING ERRCODE = 'check_violation';
    END IF;
    RETURN NEW;
END;
$$ LANGUAGE plpgsql;

CREATE TRIGGER tenders_enforce_customer_type
    BEFORE INSERT OR UPDATE OF customer_id ON tenders
    FOR EACH ROW EXECUTE FUNCTION procurement.enforce_customer_type();

-- ---------------------------------------------------------------------------
-- lots
-- A tender may consist of multiple lots, each with its own subject and
-- initial price. Bidding happens per lot.
-- ---------------------------------------------------------------------------

CREATE TABLE lots (
    id            BIGINT GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    tender_id     BIGINT       NOT NULL REFERENCES tenders (id)
                               ON DELETE CASCADE,
    lot_number    INTEGER      NOT NULL,
    name          TEXT         NOT NULL,
    description   TEXT,
    initial_price NUMERIC(18, 2) NOT NULL CHECK (initial_price >= 0),
    -- ISO 4217 alpha code; TEXT avoids CHAR padding pitfalls
    currency      TEXT         NOT NULL DEFAULT 'RUB'
                  CHECK (currency ~ '^[A-Z]{3}$'),
    category      TEXT,
    created_at    TIMESTAMPTZ  NOT NULL DEFAULT now(),
    CONSTRAINT lots_tender_number_unique UNIQUE (tender_id, lot_number),
    CONSTRAINT lots_lot_number_positive CHECK (lot_number > 0)
);

CREATE INDEX lots_category_idx   ON lots (category);

-- ---------------------------------------------------------------------------
-- contractors
-- Procurement profile of a company acting as a contractor (1:1 with companies).
-- Kept as a separate table (as required by the task) to store contractor-only
-- attributes without polluting the generic companies table.
-- ---------------------------------------------------------------------------

CREATE TABLE contractors (
    id           BIGINT GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    company_id   BIGINT        NOT NULL UNIQUE REFERENCES companies (id)
                               ON DELETE CASCADE,
    rating       NUMERIC(4, 2) CHECK (rating >= 0 AND rating <= 5),
    is_qualified BOOLEAN       NOT NULL DEFAULT TRUE,
    created_at   TIMESTAMPTZ   NOT NULL DEFAULT now()
);

COMMENT ON TABLE contractors IS
    'Contractor profile, 1:1 with companies';

CREATE TRIGGER contractors_enforce_type
    BEFORE INSERT OR UPDATE OF company_id ON contractors
    FOR EACH ROW EXECUTE FUNCTION procurement.enforce_contractor_type();

-- ---------------------------------------------------------------------------
-- bids
-- A contractor's proposal for a specific lot. Exactly one bid per lot may
-- reach status = 'winner' (enforced by a partial unique index).
-- awarded_at is set when the bid wins; CHECK guards that awarded_at is only
-- set for winners.
-- ---------------------------------------------------------------------------

CREATE TABLE bids (
    id            BIGINT GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    lot_id        BIGINT        NOT NULL REFERENCES lots (id)
                                ON DELETE CASCADE,
    contractor_id BIGINT        NOT NULL REFERENCES contractors (id)
                                ON DELETE RESTRICT,
    price         NUMERIC(18, 2) NOT NULL CHECK (price >= 0),
    status        TEXT          NOT NULL DEFAULT 'submitted'
                  CHECK (status IN ('submitted', 'withdrawn', 'winner')),
    submitted_at  TIMESTAMPTZ   NOT NULL DEFAULT now(),
    awarded_at    TIMESTAMPTZ,
    created_at    TIMESTAMPTZ   NOT NULL DEFAULT now(),
    -- a contractor may place only one bid per lot
    CONSTRAINT bids_lot_contractor_unique UNIQUE (lot_id, contractor_id),
    -- awarded_at may only exist on the winning bid
    CONSTRAINT bids_awarded_implies_winner CHECK (
        status = 'winner' OR awarded_at IS NULL
    ),
    -- the award date cannot predate the bid submission
    CONSTRAINT bids_awarded_not_before_submitted CHECK (
        awarded_at IS NULL OR awarded_at >= submitted_at
    )
);

-- Access paths for analytical queries
CREATE INDEX bids_contractor_id_idx   ON bids (contractor_id);
CREATE INDEX bids_lot_status_idx      ON bids (lot_id, status);
CREATE INDEX bids_contractor_status_idx ON bids (contractor_id, status);
CREATE INDEX bids_submitted_at_idx    ON bids (submitted_at);

-- Exactly one winner per lot (enforced by the database)
CREATE UNIQUE INDEX bids_one_winner_per_lot_idx
    ON bids (lot_id) WHERE status = 'winner';

-- Covering index for "won tenders in period" analytics:
-- winner scan by award date with no heap fetches (contractor_id, price needed
-- by the GROUP BY / SUM in the top-N query)
CREATE INDEX bids_winner_awarded_at_idx
    ON bids (awarded_at) INCLUDE (contractor_id, price)
    WHERE status = 'winner';

COMMIT;
