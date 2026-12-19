
-- Enable and enforce tenant isolation on conversations.
ALTER TABLE conversations ENABLE ROW LEVEL SECURITY;
ALTER TABLE conversations FORCE ROW LEVEL SECURITY;

CREATE POLICY conversations_tenant_isolation
ON conversations
FOR ALL
USING (
    tenant_id = current_setting('app.tenant_id', true)
)
WITH CHECK (
    tenant_id = current_setting('app.tenant_id', true)
);

-- Enable and enforce tenant isolation on messages.
ALTER TABLE messages ENABLE ROW LEVEL SECURITY;
ALTER TABLE messages FORCE ROW LEVEL SECURITY;

CREATE POLICY messages_tenant_isolation
ON messages
FOR ALL
USING (
    tenant_id = current_setting('app.tenant_id', true)
)
WITH CHECK (
    tenant_id = current_setting('app.tenant_id', true)
);

-- Allow the runtime role to access the required schema and tables.
GRANT USAGE ON SCHEMA public TO hamilton_runtime;

GRANT SELECT, INSERT
ON conversations, messages
TO hamilton_runtime;

-- Required for generating messages.id.
GRANT USAGE, SELECT
ON SEQUENCE messages_id_seq
TO hamilton_runtime;
