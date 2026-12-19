
CREATE TABLE conversations (
    id UUID PRIMARY KEY DEFAULT gen_random_uuid(),

    tenant_id TEXT NOT NULL DEFAULT 'hamilton-city',
    user_id TEXT NOT NULL DEFAULT 'anonymous',

    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),

    UNIQUE (tenant_id, id)
);

CREATE TABLE messages (
    id BIGINT GENERATED ALWAYS AS IDENTITY PRIMARY KEY,

    tenant_id TEXT NOT NULL,
    conversation_id UUID NOT NULL,

    role TEXT NOT NULL
        CHECK (role IN ('user', 'assistant')),

    content TEXT NOT NULL,

    complete BOOLEAN NOT NULL DEFAULT TRUE,

    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),

    CONSTRAINT fk_messages_conversation
        FOREIGN KEY (tenant_id, conversation_id)
        REFERENCES conversations (tenant_id, id)
        ON DELETE CASCADE
);

CREATE INDEX idx_messages_conversation
    ON messages (conversation_id, id);

CREATE INDEX idx_conversations_user
    ON conversations (tenant_id, user_id, created_at DESC);
