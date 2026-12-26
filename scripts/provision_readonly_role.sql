\set ON_ERROR_STOP on
\set ECHO none
\prompt -s 'Password for text_to_sql_reader: ' reader_password

CREATE ROLE text_to_sql_reader
    LOGIN
    PASSWORD :'reader_password'
    NOSUPERUSER
    NOCREATEDB
    NOCREATEROLE
    NOINHERIT;

GRANT CONNECT ON DATABASE vendor_payments TO text_to_sql_reader;
GRANT USAGE ON SCHEMA public TO text_to_sql_reader;
REVOKE CREATE ON SCHEMA public FROM text_to_sql_reader;
REVOKE ALL PRIVILEGES ON TABLE public.vendor_payments FROM text_to_sql_reader;
GRANT SELECT ON TABLE public.vendor_payments TO text_to_sql_reader;

ALTER ROLE text_to_sql_reader SET default_transaction_read_only = on;
ALTER ROLE text_to_sql_reader SET statement_timeout = '5s';
ALTER ROLE text_to_sql_reader SET search_path = pg_catalog, public;
