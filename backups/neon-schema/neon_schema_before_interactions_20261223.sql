--
-- PostgreSQL database dump
--

\restrict E5hBpGwGVjsKReKmXOTQ5O4w1cBBmCRo7b7JzwsbES4684Bl5pQAEOb7xB4VHcn

-- Dumped from database version 18.7 (70668ff2)
-- Dumped by pg_dump version 18.7 (Debian 18.7-1.pgdg13+5)

SET statement_timeout = 0;
SET lock_timeout = 0;
SET idle_in_transaction_session_timeout = 0;
SET transaction_timeout = 0;
SET client_encoding = 'UTF8';
SET standard_conforming_strings = on;
SELECT pg_catalog.set_config('search_path', '', false);
SET check_function_bodies = false;
SET xmloption = content;
SET client_min_messages = warning;
SET row_security = off;

--
-- Name: pre_reset_20261223; Type: SCHEMA; Schema: -; Owner: hamilton_assistant_owner
--

CREATE SCHEMA pre_reset_20261223;


ALTER SCHEMA pre_reset_20261223 OWNER TO hamilton_assistant_owner;

--
-- Name: vector; Type: EXTENSION; Schema: -; Owner: -
--

CREATE EXTENSION IF NOT EXISTS vector WITH SCHEMA public;


--
-- Name: EXTENSION vector; Type: COMMENT; Schema: -; Owner: 
--

COMMENT ON EXTENSION vector IS 'vector data type and ivfflat and hnsw access methods';


SET default_tablespace = '';

SET default_table_access_method = heap;

--
-- Name: conversations; Type: TABLE; Schema: pre_reset_20261223; Owner: hamilton_assistant_owner
--

CREATE TABLE pre_reset_20261223.conversations (
    id uuid,
    tenant_id text,
    user_id text,
    created_at timestamp with time zone
);


ALTER TABLE pre_reset_20261223.conversations OWNER TO hamilton_assistant_owner;

--
-- Name: daily_token_usage; Type: TABLE; Schema: pre_reset_20261223; Owner: hamilton_assistant_owner
--

CREATE TABLE pre_reset_20261223.daily_token_usage (
    tenant_id text,
    user_id text,
    usage_date date,
    daily_limit_tokens bigint,
    used_tokens bigint,
    reserved_tokens bigint,
    updated_at timestamp with time zone
);


ALTER TABLE pre_reset_20261223.daily_token_usage OWNER TO hamilton_assistant_owner;

--
-- Name: messages; Type: TABLE; Schema: pre_reset_20261223; Owner: hamilton_assistant_owner
--

CREATE TABLE pre_reset_20261223.messages (
    id bigint,
    tenant_id text,
    conversation_id uuid,
    role text,
    content text,
    complete boolean,
    created_at timestamp with time zone
);


ALTER TABLE pre_reset_20261223.messages OWNER TO hamilton_assistant_owner;

--
-- Name: model_usage_records; Type: TABLE; Schema: pre_reset_20261223; Owner: hamilton_assistant_owner
--

CREATE TABLE pre_reset_20261223.model_usage_records (
    tenant_id text,
    request_id uuid,
    user_id text,
    conversation_id uuid,
    model text,
    input_tokens bigint,
    output_tokens bigint,
    total_tokens bigint,
    estimated_cost_usd numeric(14,8),
    status text,
    created_at timestamp with time zone
);


ALTER TABLE pre_reset_20261223.model_usage_records OWNER TO hamilton_assistant_owner;

--
-- Name: token_reservations; Type: TABLE; Schema: pre_reset_20261223; Owner: hamilton_assistant_owner
--

CREATE TABLE pre_reset_20261223.token_reservations (
    tenant_id text,
    request_id uuid,
    user_id text,
    usage_date date,
    reserved_tokens bigint,
    actual_tokens bigint,
    status text,
    created_at timestamp with time zone,
    completed_at timestamp with time zone
);


ALTER TABLE pre_reset_20261223.token_reservations OWNER TO hamilton_assistant_owner;

--
-- Name: conversations; Type: TABLE; Schema: public; Owner: hamilton_assistant_owner
--

CREATE TABLE public.conversations (
    id uuid DEFAULT gen_random_uuid() NOT NULL,
    tenant_id text DEFAULT 'hamilton-city'::text NOT NULL,
    user_id text DEFAULT 'anonymous'::text NOT NULL,
    created_at timestamp with time zone DEFAULT now() NOT NULL
);

ALTER TABLE ONLY public.conversations FORCE ROW LEVEL SECURITY;


ALTER TABLE public.conversations OWNER TO hamilton_assistant_owner;

--
-- Name: daily_token_usage; Type: TABLE; Schema: public; Owner: hamilton_assistant_owner
--

CREATE TABLE public.daily_token_usage (
    tenant_id text NOT NULL,
    user_id text NOT NULL,
    usage_date date NOT NULL,
    daily_limit_tokens bigint NOT NULL,
    used_tokens bigint DEFAULT 0 NOT NULL,
    reserved_tokens bigint DEFAULT 0 NOT NULL,
    updated_at timestamp with time zone DEFAULT now() NOT NULL,
    CONSTRAINT daily_token_usage_daily_limit_tokens_check CHECK ((daily_limit_tokens > 0)),
    CONSTRAINT daily_token_usage_reserved_tokens_check CHECK ((reserved_tokens >= 0)),
    CONSTRAINT daily_token_usage_used_tokens_check CHECK ((used_tokens >= 0))
);

ALTER TABLE ONLY public.daily_token_usage FORCE ROW LEVEL SECURITY;


ALTER TABLE public.daily_token_usage OWNER TO hamilton_assistant_owner;

--
-- Name: document_chunk_embeddings; Type: TABLE; Schema: public; Owner: hamilton_assistant_owner
--

CREATE TABLE public.document_chunk_embeddings (
    chunk_id bigint NOT NULL,
    embedding_model text NOT NULL,
    embedding public.vector(1536) NOT NULL,
    dimensions smallint DEFAULT 1536 NOT NULL,
    token_count integer NOT NULL,
    created_at timestamp with time zone DEFAULT now() NOT NULL,
    CONSTRAINT document_chunk_embeddings_dimensions_check CHECK ((dimensions = 1536)),
    CONSTRAINT document_chunk_embeddings_embedding_model_check CHECK ((length(TRIM(BOTH FROM embedding_model)) > 0)),
    CONSTRAINT document_chunk_embeddings_token_count_check CHECK ((token_count >= 0))
);


ALTER TABLE public.document_chunk_embeddings OWNER TO hamilton_assistant_owner;

--
-- Name: document_chunks; Type: TABLE; Schema: public; Owner: hamilton_assistant_owner
--

CREATE TABLE public.document_chunks (
    id bigint NOT NULL,
    source_document_id bigint NOT NULL,
    chunk_index integer NOT NULL,
    content text NOT NULL,
    start_char integer NOT NULL,
    end_char integer NOT NULL,
    metadata jsonb DEFAULT '{}'::jsonb NOT NULL,
    content_hash character(64) NOT NULL,
    created_at timestamp with time zone DEFAULT now() NOT NULL,
    CONSTRAINT document_chunks_check CHECK ((end_char > start_char)),
    CONSTRAINT document_chunks_chunk_index_check CHECK ((chunk_index >= 0)),
    CONSTRAINT document_chunks_content_check CHECK ((length(TRIM(BOTH FROM content)) > 0)),
    CONSTRAINT document_chunks_content_hash_check CHECK ((content_hash ~ '^[a-fA-F0-9]{64}$'::text)),
    CONSTRAINT document_chunks_start_char_check CHECK ((start_char >= 0))
);


ALTER TABLE public.document_chunks OWNER TO hamilton_assistant_owner;

--
-- Name: document_chunks_id_seq; Type: SEQUENCE; Schema: public; Owner: hamilton_assistant_owner
--

ALTER TABLE public.document_chunks ALTER COLUMN id ADD GENERATED ALWAYS AS IDENTITY (
    SEQUENCE NAME public.document_chunks_id_seq
    START WITH 1
    INCREMENT BY 1
    NO MINVALUE
    NO MAXVALUE
    CACHE 1
);


--
-- Name: messages; Type: TABLE; Schema: public; Owner: hamilton_assistant_owner
--

CREATE TABLE public.messages (
    id bigint NOT NULL,
    tenant_id text NOT NULL,
    conversation_id uuid NOT NULL,
    role text NOT NULL,
    content text NOT NULL,
    complete boolean DEFAULT true NOT NULL,
    created_at timestamp with time zone DEFAULT now() NOT NULL,
    CONSTRAINT messages_role_check CHECK ((role = ANY (ARRAY['user'::text, 'assistant'::text])))
);

ALTER TABLE ONLY public.messages FORCE ROW LEVEL SECURITY;


ALTER TABLE public.messages OWNER TO hamilton_assistant_owner;

--
-- Name: messages_id_seq; Type: SEQUENCE; Schema: public; Owner: hamilton_assistant_owner
--

ALTER TABLE public.messages ALTER COLUMN id ADD GENERATED ALWAYS AS IDENTITY (
    SEQUENCE NAME public.messages_id_seq
    START WITH 1
    INCREMENT BY 1
    NO MINVALUE
    NO MAXVALUE
    CACHE 1
);


--
-- Name: model_usage_records; Type: TABLE; Schema: public; Owner: hamilton_assistant_owner
--

CREATE TABLE public.model_usage_records (
    tenant_id text NOT NULL,
    request_id uuid NOT NULL,
    user_id text NOT NULL,
    conversation_id uuid,
    model text NOT NULL,
    input_tokens bigint NOT NULL,
    output_tokens bigint NOT NULL,
    total_tokens bigint GENERATED ALWAYS AS ((input_tokens + output_tokens)) STORED,
    estimated_cost_usd numeric(14,8),
    status text NOT NULL,
    created_at timestamp with time zone DEFAULT now() NOT NULL,
    CONSTRAINT chk_usage_cost CHECK (((estimated_cost_usd IS NULL) OR (estimated_cost_usd >= (0)::numeric))),
    CONSTRAINT model_usage_records_input_tokens_check CHECK ((input_tokens >= 0)),
    CONSTRAINT model_usage_records_output_tokens_check CHECK ((output_tokens >= 0)),
    CONSTRAINT model_usage_records_status_check CHECK ((status = ANY (ARRAY['success'::text, 'error'::text, 'interrupted'::text])))
);

ALTER TABLE ONLY public.model_usage_records FORCE ROW LEVEL SECURITY;


ALTER TABLE public.model_usage_records OWNER TO hamilton_assistant_owner;

--
-- Name: schema_migrations; Type: TABLE; Schema: public; Owner: hamilton_assistant_owner
--

CREATE TABLE public.schema_migrations (
    version text NOT NULL,
    applied_at timestamp with time zone DEFAULT now() NOT NULL
);


ALTER TABLE public.schema_migrations OWNER TO hamilton_assistant_owner;

--
-- Name: source_documents; Type: TABLE; Schema: public; Owner: hamilton_assistant_owner
--

CREATE TABLE public.source_documents (
    id bigint NOT NULL,
    source_url text NOT NULL,
    title text DEFAULT ''::text NOT NULL,
    content text NOT NULL,
    content_hash character(64) NOT NULL,
    content_type text,
    etag text,
    last_modified text,
    raw_file_path text,
    processed_file_path text,
    source_metadata jsonb DEFAULT '{}'::jsonb NOT NULL,
    fetched_at timestamp with time zone DEFAULT now() NOT NULL,
    created_at timestamp with time zone DEFAULT now() NOT NULL,
    updated_at timestamp with time zone DEFAULT now() NOT NULL,
    is_active boolean DEFAULT true NOT NULL,
    CONSTRAINT source_documents_content_check CHECK ((length(TRIM(BOTH FROM content)) > 0)),
    CONSTRAINT source_documents_content_hash_check CHECK ((content_hash ~ '^[a-fA-F0-9]{64}$'::text)),
    CONSTRAINT source_documents_source_url_check CHECK ((source_url ~ '^https?://'::text))
);


ALTER TABLE public.source_documents OWNER TO hamilton_assistant_owner;

--
-- Name: source_documents_id_seq; Type: SEQUENCE; Schema: public; Owner: hamilton_assistant_owner
--

ALTER TABLE public.source_documents ALTER COLUMN id ADD GENERATED ALWAYS AS IDENTITY (
    SEQUENCE NAME public.source_documents_id_seq
    START WITH 1
    INCREMENT BY 1
    NO MINVALUE
    NO MAXVALUE
    CACHE 1
);


--
-- Name: token_reservations; Type: TABLE; Schema: public; Owner: hamilton_assistant_owner
--

CREATE TABLE public.token_reservations (
    tenant_id text NOT NULL,
    request_id uuid NOT NULL,
    user_id text NOT NULL,
    usage_date date NOT NULL,
    reserved_tokens bigint NOT NULL,
    actual_tokens bigint,
    status text DEFAULT 'reserved'::text NOT NULL,
    created_at timestamp with time zone DEFAULT now() NOT NULL,
    completed_at timestamp with time zone,
    CONSTRAINT token_reservations_actual_tokens_check CHECK (((actual_tokens IS NULL) OR (actual_tokens >= 0))),
    CONSTRAINT token_reservations_reserved_tokens_check CHECK ((reserved_tokens > 0)),
    CONSTRAINT token_reservations_status_check CHECK ((status = ANY (ARRAY['reserved'::text, 'settled'::text, 'released'::text])))
);

ALTER TABLE ONLY public.token_reservations FORCE ROW LEVEL SECURITY;


ALTER TABLE public.token_reservations OWNER TO hamilton_assistant_owner;

--
-- Name: conversations conversations_pkey; Type: CONSTRAINT; Schema: public; Owner: hamilton_assistant_owner
--

ALTER TABLE ONLY public.conversations
    ADD CONSTRAINT conversations_pkey PRIMARY KEY (id);


--
-- Name: conversations conversations_tenant_id_id_key; Type: CONSTRAINT; Schema: public; Owner: hamilton_assistant_owner
--

ALTER TABLE ONLY public.conversations
    ADD CONSTRAINT conversations_tenant_id_id_key UNIQUE (tenant_id, id);


--
-- Name: daily_token_usage daily_token_usage_pkey; Type: CONSTRAINT; Schema: public; Owner: hamilton_assistant_owner
--

ALTER TABLE ONLY public.daily_token_usage
    ADD CONSTRAINT daily_token_usage_pkey PRIMARY KEY (tenant_id, user_id, usage_date);


--
-- Name: document_chunks document_chunks_pkey; Type: CONSTRAINT; Schema: public; Owner: hamilton_assistant_owner
--

ALTER TABLE ONLY public.document_chunks
    ADD CONSTRAINT document_chunks_pkey PRIMARY KEY (id);


--
-- Name: messages messages_pkey; Type: CONSTRAINT; Schema: public; Owner: hamilton_assistant_owner
--

ALTER TABLE ONLY public.messages
    ADD CONSTRAINT messages_pkey PRIMARY KEY (id);


--
-- Name: model_usage_records model_usage_records_pkey; Type: CONSTRAINT; Schema: public; Owner: hamilton_assistant_owner
--

ALTER TABLE ONLY public.model_usage_records
    ADD CONSTRAINT model_usage_records_pkey PRIMARY KEY (tenant_id, request_id);


--
-- Name: document_chunk_embeddings pk_document_chunk_embeddings; Type: CONSTRAINT; Schema: public; Owner: hamilton_assistant_owner
--

ALTER TABLE ONLY public.document_chunk_embeddings
    ADD CONSTRAINT pk_document_chunk_embeddings PRIMARY KEY (chunk_id, embedding_model);


--
-- Name: schema_migrations schema_migrations_pkey; Type: CONSTRAINT; Schema: public; Owner: hamilton_assistant_owner
--

ALTER TABLE ONLY public.schema_migrations
    ADD CONSTRAINT schema_migrations_pkey PRIMARY KEY (version);


--
-- Name: source_documents source_documents_pkey; Type: CONSTRAINT; Schema: public; Owner: hamilton_assistant_owner
--

ALTER TABLE ONLY public.source_documents
    ADD CONSTRAINT source_documents_pkey PRIMARY KEY (id);


--
-- Name: source_documents source_documents_source_url_key; Type: CONSTRAINT; Schema: public; Owner: hamilton_assistant_owner
--

ALTER TABLE ONLY public.source_documents
    ADD CONSTRAINT source_documents_source_url_key UNIQUE (source_url);


--
-- Name: token_reservations token_reservations_pkey; Type: CONSTRAINT; Schema: public; Owner: hamilton_assistant_owner
--

ALTER TABLE ONLY public.token_reservations
    ADD CONSTRAINT token_reservations_pkey PRIMARY KEY (tenant_id, request_id);


--
-- Name: document_chunks uq_document_chunks_position; Type: CONSTRAINT; Schema: public; Owner: hamilton_assistant_owner
--

ALTER TABLE ONLY public.document_chunks
    ADD CONSTRAINT uq_document_chunks_position UNIQUE (source_document_id, chunk_index);


--
-- Name: idx_conversations_user; Type: INDEX; Schema: public; Owner: hamilton_assistant_owner
--

CREATE INDEX idx_conversations_user ON public.conversations USING btree (tenant_id, user_id, created_at DESC);


--
-- Name: idx_daily_token_usage_user; Type: INDEX; Schema: public; Owner: hamilton_assistant_owner
--

CREATE INDEX idx_daily_token_usage_user ON public.daily_token_usage USING btree (tenant_id, user_id, usage_date DESC);


--
-- Name: idx_document_chunk_embeddings_model; Type: INDEX; Schema: public; Owner: hamilton_assistant_owner
--

CREATE INDEX idx_document_chunk_embeddings_model ON public.document_chunk_embeddings USING btree (embedding_model);


--
-- Name: idx_document_chunk_embeddings_vector; Type: INDEX; Schema: public; Owner: hamilton_assistant_owner
--

CREATE INDEX idx_document_chunk_embeddings_vector ON public.document_chunk_embeddings USING hnsw (embedding public.vector_cosine_ops);


--
-- Name: idx_document_chunks_search_vector; Type: INDEX; Schema: public; Owner: hamilton_assistant_owner
--

CREATE INDEX idx_document_chunks_search_vector ON public.document_chunks USING gin (to_tsvector('english'::regconfig, content));


--
-- Name: idx_document_chunks_source_document; Type: INDEX; Schema: public; Owner: hamilton_assistant_owner
--

CREATE INDEX idx_document_chunks_source_document ON public.document_chunks USING btree (source_document_id, chunk_index);


--
-- Name: idx_messages_conversation; Type: INDEX; Schema: public; Owner: hamilton_assistant_owner
--

CREATE INDEX idx_messages_conversation ON public.messages USING btree (conversation_id, id);


--
-- Name: idx_model_usage_user; Type: INDEX; Schema: public; Owner: hamilton_assistant_owner
--

CREATE INDEX idx_model_usage_user ON public.model_usage_records USING btree (tenant_id, user_id, created_at DESC);


--
-- Name: idx_source_documents_active; Type: INDEX; Schema: public; Owner: hamilton_assistant_owner
--

CREATE INDEX idx_source_documents_active ON public.source_documents USING btree (id) WHERE (is_active = true);


--
-- Name: idx_source_documents_updated; Type: INDEX; Schema: public; Owner: hamilton_assistant_owner
--

CREATE INDEX idx_source_documents_updated ON public.source_documents USING btree (updated_at DESC);


--
-- Name: document_chunk_embeddings document_chunk_embeddings_chunk_id_fkey; Type: FK CONSTRAINT; Schema: public; Owner: hamilton_assistant_owner
--

ALTER TABLE ONLY public.document_chunk_embeddings
    ADD CONSTRAINT document_chunk_embeddings_chunk_id_fkey FOREIGN KEY (chunk_id) REFERENCES public.document_chunks(id) ON DELETE CASCADE;


--
-- Name: document_chunks document_chunks_source_document_id_fkey; Type: FK CONSTRAINT; Schema: public; Owner: hamilton_assistant_owner
--

ALTER TABLE ONLY public.document_chunks
    ADD CONSTRAINT document_chunks_source_document_id_fkey FOREIGN KEY (source_document_id) REFERENCES public.source_documents(id) ON DELETE CASCADE;


--
-- Name: messages fk_messages_conversation; Type: FK CONSTRAINT; Schema: public; Owner: hamilton_assistant_owner
--

ALTER TABLE ONLY public.messages
    ADD CONSTRAINT fk_messages_conversation FOREIGN KEY (tenant_id, conversation_id) REFERENCES public.conversations(tenant_id, id) ON DELETE CASCADE;


--
-- Name: token_reservations fk_reservation_daily_usage; Type: FK CONSTRAINT; Schema: public; Owner: hamilton_assistant_owner
--

ALTER TABLE ONLY public.token_reservations
    ADD CONSTRAINT fk_reservation_daily_usage FOREIGN KEY (tenant_id, user_id, usage_date) REFERENCES public.daily_token_usage(tenant_id, user_id, usage_date);


--
-- Name: model_usage_records fk_usage_reservation; Type: FK CONSTRAINT; Schema: public; Owner: hamilton_assistant_owner
--

ALTER TABLE ONLY public.model_usage_records
    ADD CONSTRAINT fk_usage_reservation FOREIGN KEY (tenant_id, request_id) REFERENCES public.token_reservations(tenant_id, request_id);


--
-- Name: conversations; Type: ROW SECURITY; Schema: public; Owner: hamilton_assistant_owner
--

ALTER TABLE public.conversations ENABLE ROW LEVEL SECURITY;

--
-- Name: conversations conversations_tenant_isolation; Type: POLICY; Schema: public; Owner: hamilton_assistant_owner
--

CREATE POLICY conversations_tenant_isolation ON public.conversations USING ((tenant_id = current_setting('app.tenant_id'::text, true))) WITH CHECK ((tenant_id = current_setting('app.tenant_id'::text, true)));


--
-- Name: daily_token_usage; Type: ROW SECURITY; Schema: public; Owner: hamilton_assistant_owner
--

ALTER TABLE public.daily_token_usage ENABLE ROW LEVEL SECURITY;

--
-- Name: daily_token_usage daily_token_usage_tenant_isolation; Type: POLICY; Schema: public; Owner: hamilton_assistant_owner
--

CREATE POLICY daily_token_usage_tenant_isolation ON public.daily_token_usage USING ((tenant_id = current_setting('app.tenant_id'::text, true))) WITH CHECK ((tenant_id = current_setting('app.tenant_id'::text, true)));


--
-- Name: messages; Type: ROW SECURITY; Schema: public; Owner: hamilton_assistant_owner
--

ALTER TABLE public.messages ENABLE ROW LEVEL SECURITY;

--
-- Name: messages messages_tenant_isolation; Type: POLICY; Schema: public; Owner: hamilton_assistant_owner
--

CREATE POLICY messages_tenant_isolation ON public.messages USING ((tenant_id = current_setting('app.tenant_id'::text, true))) WITH CHECK ((tenant_id = current_setting('app.tenant_id'::text, true)));


--
-- Name: model_usage_records; Type: ROW SECURITY; Schema: public; Owner: hamilton_assistant_owner
--

ALTER TABLE public.model_usage_records ENABLE ROW LEVEL SECURITY;

--
-- Name: model_usage_records model_usage_records_tenant_isolation; Type: POLICY; Schema: public; Owner: hamilton_assistant_owner
--

CREATE POLICY model_usage_records_tenant_isolation ON public.model_usage_records USING ((tenant_id = current_setting('app.tenant_id'::text, true))) WITH CHECK ((tenant_id = current_setting('app.tenant_id'::text, true)));


--
-- Name: token_reservations; Type: ROW SECURITY; Schema: public; Owner: hamilton_assistant_owner
--

ALTER TABLE public.token_reservations ENABLE ROW LEVEL SECURITY;

--
-- Name: token_reservations token_reservations_tenant_isolation; Type: POLICY; Schema: public; Owner: hamilton_assistant_owner
--

CREATE POLICY token_reservations_tenant_isolation ON public.token_reservations USING ((tenant_id = current_setting('app.tenant_id'::text, true))) WITH CHECK ((tenant_id = current_setting('app.tenant_id'::text, true)));


--
-- Name: SCHEMA public; Type: ACL; Schema: -; Owner: pg_database_owner
--

GRANT USAGE ON SCHEMA public TO hamilton_runtime;
GRANT USAGE ON SCHEMA public TO hamilton_ingest;


--
-- Name: TABLE conversations; Type: ACL; Schema: public; Owner: hamilton_assistant_owner
--

GRANT SELECT,INSERT ON TABLE public.conversations TO hamilton_runtime;


--
-- Name: TABLE daily_token_usage; Type: ACL; Schema: public; Owner: hamilton_assistant_owner
--

GRANT SELECT,INSERT,UPDATE ON TABLE public.daily_token_usage TO hamilton_runtime;


--
-- Name: TABLE document_chunk_embeddings; Type: ACL; Schema: public; Owner: hamilton_assistant_owner
--

GRANT SELECT ON TABLE public.document_chunk_embeddings TO hamilton_runtime;
GRANT SELECT,INSERT,UPDATE ON TABLE public.document_chunk_embeddings TO hamilton_ingest;


--
-- Name: TABLE document_chunks; Type: ACL; Schema: public; Owner: hamilton_assistant_owner
--

GRANT SELECT ON TABLE public.document_chunks TO hamilton_runtime;
GRANT SELECT,INSERT,DELETE,UPDATE ON TABLE public.document_chunks TO hamilton_ingest;


--
-- Name: SEQUENCE document_chunks_id_seq; Type: ACL; Schema: public; Owner: hamilton_assistant_owner
--

GRANT SELECT,USAGE ON SEQUENCE public.document_chunks_id_seq TO hamilton_ingest;


--
-- Name: TABLE messages; Type: ACL; Schema: public; Owner: hamilton_assistant_owner
--

GRANT SELECT,INSERT ON TABLE public.messages TO hamilton_runtime;


--
-- Name: SEQUENCE messages_id_seq; Type: ACL; Schema: public; Owner: hamilton_assistant_owner
--

GRANT SELECT,USAGE ON SEQUENCE public.messages_id_seq TO hamilton_runtime;


--
-- Name: TABLE model_usage_records; Type: ACL; Schema: public; Owner: hamilton_assistant_owner
--

GRANT SELECT,INSERT ON TABLE public.model_usage_records TO hamilton_runtime;


--
-- Name: TABLE source_documents; Type: ACL; Schema: public; Owner: hamilton_assistant_owner
--

GRANT SELECT ON TABLE public.source_documents TO hamilton_runtime;
GRANT SELECT,INSERT,DELETE,UPDATE ON TABLE public.source_documents TO hamilton_ingest;


--
-- Name: SEQUENCE source_documents_id_seq; Type: ACL; Schema: public; Owner: hamilton_assistant_owner
--

GRANT SELECT,USAGE ON SEQUENCE public.source_documents_id_seq TO hamilton_ingest;


--
-- Name: TABLE token_reservations; Type: ACL; Schema: public; Owner: hamilton_assistant_owner
--

GRANT SELECT,INSERT,UPDATE ON TABLE public.token_reservations TO hamilton_runtime;


--
-- Name: DEFAULT PRIVILEGES FOR SEQUENCES; Type: DEFAULT ACL; Schema: public; Owner: cloud_admin
--

ALTER DEFAULT PRIVILEGES FOR ROLE cloud_admin IN SCHEMA public GRANT ALL ON SEQUENCES TO neon_superuser WITH GRANT OPTION;


--
-- Name: DEFAULT PRIVILEGES FOR TABLES; Type: DEFAULT ACL; Schema: public; Owner: cloud_admin
--

ALTER DEFAULT PRIVILEGES FOR ROLE cloud_admin IN SCHEMA public GRANT SELECT,INSERT,DELETE,TRUNCATE,MAINTAIN,UPDATE ON TABLES TO neon_superuser WITH GRANT OPTION;


--
-- PostgreSQL database dump complete
--

\unrestrict E5hBpGwGVjsKReKmXOTQ5O4w1cBBmCRo7b7JzwsbES4684Bl5pQAEOb7xB4VHcn

