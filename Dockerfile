
FROM postgres:17-alpine

ARG PGVECTOR_VERSION=v0.8.7

RUN apk add --no-cache --virtual .build-deps build-base git \
    && git clone --depth 1 --branch "${PGVECTOR_VERSION}" \
        https://github.com/pgvector/pgvector.git /tmp/pgvector \
    && make -C /tmp/pgvector with_llvm=0 \
    && make -C /tmp/pgvector with_llvm=0 install \
    && rm -rf /tmp/pgvector \
    && apk del .build-deps
